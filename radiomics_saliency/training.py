import hashlib
import json
import os
import time
from pathlib import PurePath

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import matthews_corrcoef, f1_score, accuracy_score, classification_report
from tqdm import tqdm

from radiomics_saliency import config
from radiomics_saliency.feature_extraction import FEATURE_VERSION, generate_features
from radiomics_saliency.models import get_model
from radiomics_saliency.timing import report, timed


class ModelTrainer:
    def __init__(self,
                 model: torch.nn.Module,
                 device: torch.device,
                 texture_statistics_matrices,
                 labels,
                 train_indices,
                 val_indices,
                 test_texture_statistics_matrices,
                 test_labels,
                 storage_path: str,
                 batch_size: int):
        self.model = model
        self.device = device
        self.data = texture_statistics_matrices
        self.labels = np.asarray(labels).reshape(-1)
        self.train_indices = train_indices
        self.val_indices = val_indices
        self.test_data = test_texture_statistics_matrices
        self.test_labels = np.asarray(test_labels).reshape(-1)
        self.current_epoch = 1
        self.best_metric = 0
        self.patience_value = 40
        self.storage_path = storage_path
        self.model_metrics = {}
        self.batch_size = batch_size
        self.class_weights = self._class_weights()

    def _class_weights(self):
        """Per-class loss weights for config.class_weighting, or None for an unweighted loss.

        'balanced' weights class c by n_train / (n_classes * n_train_c), from the TRAINING
        indices only (the dev and test labels never inform training). Every class then
        contributes equally to the loss, so a model that leans toward the majority class --
        38 fatty vs 17 normal patients on liver -- no longer wins on loss alone. A class
        absent from the training indices gets weight 0 instead of a division by zero.
        """
        if config.class_weighting == 'none':
            return None
        n_classes = int(max(self.labels.max(), self.test_labels.max())) + 1
        counts = np.bincount(self.labels[self.train_indices], minlength=n_classes).astype(float)
        weights = np.where(counts > 0, counts.sum() / (n_classes * np.maximum(counts, 1)), 0.0)
        return torch.as_tensor(weights, dtype=torch.float, device=self.device)

    def eval_model(self, eval_data, eval_labels):
        predicted_labels = []
        all_logits = []
        self.model.eval()
        with torch.no_grad():
            for example in tqdm(eval_data):
                texture_matrices = example.reshape(1, -1).to(self.device)
                logits = self.model.forward(texture_matrices)
                all_logits.append(logits)
                predicted_labels += torch.argmax(logits, dim=1).cpu().detach().numpy().tolist()
        eval_labels = np.asarray(eval_labels).reshape(-1)
        # Mean cross-entropy -- the training loss, class weights included, on held-out
        # data, so selecting on dev loss judges the same objective training optimises.
        # Labels are the class indices the model was trained on (same as train_step).
        loss = F.cross_entropy(
            torch.cat(all_logits, dim=0),
            torch.as_tensor(eval_labels, dtype=torch.long, device=self.device),
            weight=self.class_weights).item()
        mcc = matthews_corrcoef(predicted_labels, eval_labels)
        f1_scores = f1_score(predicted_labels, eval_labels, average=None)
        f1_avg = f1_score(predicted_labels, eval_labels, average='weighted')
        epoch_accuracy = accuracy_score(predicted_labels, eval_labels)
        metrics_dict = {
            "mcc": mcc,
            "f1": {k: v for (k, v) in zip(range(1, len(f1_scores) + 1), f1_scores)},
            "f1_avg": f1_avg,
            "accuracy": epoch_accuracy,
            "loss": loss,
        }
        return predicted_labels, metrics_dict, classification_report(predicted_labels, eval_labels)

    def eval_model_by_indices(self, eval_indices: np.ndarray):
        return self.eval_model(self.data[eval_indices], self.labels[eval_indices])

    def eval_test_model(self):
        return self.eval_model(self.test_data, self.test_labels)

    def train_step(self, optimizer, criterion):
        self.model.train()
        print(f'Train epoch {self.current_epoch + 1}')
        epoch_losses = []
        train_preds = []
        with tqdm(total=len(self.train_indices)) as progress:
            batches = np.array_split(self.train_indices, len(self.train_indices) // self.batch_size)
            for i in batches:
                data = self.data[i]
                texture_matrices = data.to(self.device).reshape(-1, data.shape[1])
                label = torch.as_tensor(self.labels[i], dtype=torch.long, device=self.device).reshape(-1)
                optimizer.zero_grad()
                # Raw logits, NOT softmax probabilities: CrossEntropyLoss applies its own
                # log-softmax, so passing probabilities in squashed the gradient twice.
                # That shallow gradient is what stopped deeper nets training at all -- an
                # 8-layer MLP sat at MCC 0 for the whole patience window. argmax is
                # unchanged by the monotone softmax, so the reported predictions are not
                # affected by removing it; only the gradient is.
                logits = self.model.forward(texture_matrices)
                prediction = torch.argmax(logits, dim=1)
                train_preds += prediction.type(torch.LongTensor).cpu().detach().numpy().tolist()
                loss = criterion(logits, label)
                loss.backward()
                optimizer.step()
                epoch_losses.append(loss.item())
                progress.set_postfix(loss=np.mean(epoch_losses), epoch=self.current_epoch, refresh=False)
                progress.update(len(i))

    def train_model(self):
        criterion = torch.nn.CrossEntropyLoss(weight=self.class_weights)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=float(config.learning_rate))
        epochs_without_improvement = 0
        # 'mcc': higher is better, starting from 0 so a single-class model (MCC 0) never
        # counts as an improvement. 'loss': lower is better, so the first epoch always
        # improves on +inf. See config.selection_criterion.
        by_loss = config.selection_criterion == 'loss'
        if by_loss:
            self.best_metric = float('inf')
        # The first config.warmup_epochs epochs always train: no checkpoint is taken and
        # patience does not run, so neither an early lucky dev score nor a slow start
        # (MCC stuck at 0) can end training before the model has learned anything.
        warmup = int(config.warmup_epochs)
        # Optional early candidate inside the warm-up: the model at config.snapshot_epoch
        # is checkpointed whatever its dev score, and every later epoch must beat that
        # score to replace it. Some liver splits generalise best early and overfit later,
        # so this keeps an early model in the running without letting the noisy early
        # epochs around it be selected.
        snapshot = int(config.snapshot_epoch)
        if snapshot and snapshot > warmup:
            raise ValueError(f'snapshot_epoch ({snapshot}) must lie inside the warm-up '
                             f'({warmup} epochs); after it every epoch is a candidate anyway.')

        def checkpoint(metrics, value, why):
            print(f'Epoch {self.current_epoch} {why}.')
            torch.save(self.model.state_dict(), f'{self.storage_path}/weights.pth')
            self.best_metric = value
            metrics['epoch'] = self.current_epoch
            self.model_metrics['dev'] = metrics
            with open(f'{self.storage_path}/validation.json', 'w') as f:
                f.write(json.dumps(metrics))

        while True:
            self.train_step(optimizer, criterion)
            print(f'Development set evaluation epoch {self.current_epoch}')
            _, val_metrics, val_report = self.eval_model_by_indices(self.val_indices)
            print(val_report)
            epoch_matthews = val_metrics['mcc']
            print(f'mcc={epoch_matthews} loss={val_metrics["loss"]:.4f}')
            score = val_metrics['loss'] if by_loss else epoch_matthews
            if snapshot and self.current_epoch == snapshot:
                checkpoint(val_metrics, score, f'is the warm-up snapshot (candidate checkpoint)')
            elif self.current_epoch <= warmup:
                print(f'Epoch {self.current_epoch}: warm-up ({warmup} epochs), not selectable.')
            elif (score < self.best_metric) if by_loss else (score > self.best_metric):
                checkpoint(val_metrics, score, f'has dev {"loss" if by_loss else "MCC"} improvement')
                epochs_without_improvement = 0
            else:
                epochs_without_improvement = epochs_without_improvement + 1
            if epochs_without_improvement >= self.patience_value:
                break
            self.current_epoch = self.current_epoch + 1
        best_path = f'{self.storage_path}/weights.pth'
        if os.path.exists(best_path):
            self.model.load_state_dict(torch.load(best_path, map_location=self.device))
        else:
            # No epoch ever beat the initial metric. That happens when masking is severe
            # enough that the model collapses to a single class (MCC 0), and it is a real
            # result worth recording -- not a crash. Keep the final weights and persist
            # them so the rest of the pipeline still finds a checkpoint.
            print('WARNING: no epoch improved on the initial metric; '
                  'evaluating final weights instead of a best checkpoint.')
            torch.save(self.model.state_dict(), best_path)
        _, test_metrics, test_report = self.eval_test_model()
        self.model_metrics['test'] = test_metrics
        with open(f'{self.storage_path}/test.json', 'w') as f:
            f.write(json.dumps(test_metrics))
        print(f'Test set evaluation')
        print(test_report)


def base_seed_key(model_path) -> str:
    """'<dataset>/<split>' for a base model directory (``<OUT>/<dataset>/<split>``).

    Built from the two trailing path components rather than the full path, so the same
    training gets the same seed wherever the results tree lives."""
    return '/'.join(PurePath(os.path.normpath(model_path)).parts[-2:])


def training_seed(seed_key: str, attempt: int = 0) -> int:
    """Unique, reproducible torch seed for one training run.

    ``seed_key`` names the run -- '<dataset>/<split>' for a base model,
    '<dataset>/<split>/<condition dir>' for a ROAR/KAR retrain -- and ``attempt`` numbers
    deliberate re-runs of it. Hashing (not e.g. split*1000 + k) keeps every key/attempt
    pair on its own seed without a registry of offsets, and gives the same seed on every
    machine and Python version (unlike the salted built-in hash()).
    """
    digest = hashlib.sha256(f'{seed_key}#attempt{int(attempt)}'.encode()).digest()
    return int.from_bytes(digest[:4], 'little') & 0x7FFFFFFF


def _check_feature_version(model_path, skip_training):
    """Refuse cached features or weights produced by older texture-feature definitions.

    Anything already in ``model_path`` -- feature caches, or the weights a skip-training
    run would load -- must come from the current FEATURE_VERSION. A directory written
    before versioning has no stamp and counts as version 1. Reusing it would pair a model
    trained on the old features with features computed by the new layers, and every
    saliency map, RFAM ranking and retrain built on top would be silently inconsistent.
    """
    has_cache = os.path.exists(f'{model_path}/features_cache.pt')
    loads_weights = skip_training and os.path.exists(f'{model_path}/weights.pth')
    if not (has_cache or loads_weights):
        return
    stamp = f'{model_path}/feature_version.json'
    data = json.load(open(stamp)) if os.path.exists(stamp) else {}
    found = data.get('feature_version', 1)
    if found != FEATURE_VERSION:
        raise RuntimeError(
            f'{model_path} holds features/weights from texture-feature definition version '
            f'{found}, but the code is at version {FEATURE_VERSION}. They cannot be reused: '
            f'run into a fresh results directory (or delete this split\'s caches, weights '
            f'and maps) so the base model is retrained on the current features.')
    # A stamp without the key predates --grey-levels: those runs all used the raw 256.
    found_levels = data.get('grey_levels', 256)
    if found_levels != config.grey_levels:
        raise RuntimeError(
            f'{model_path} holds features/weights computed at {found_levels} grey levels, but '
            f'this run quantises to {config.grey_levels}. Run into a fresh results directory.')
    # Likewise --glszm-max-size: no key = 0, the image width every earlier run used.
    found_glszm = data.get('glszm_max_size', 0)
    if found_glszm != config.glszm_max_size:
        raise RuntimeError(
            f'{model_path} holds features/weights with GLSZM max zone size {found_glszm} (0 = image '
            f'width), but this run uses {config.glszm_max_size}. Run into a fresh results directory.')


def train_and_evaluate_model(images, labels, indices_train, indices_dev, test_images,
                              test_labels, extraction_parameters, device, model_path,
                              feature_count, unique_labels, skip_training,
                              model_type_name, masks=None, test_masks=None,
                              seed_key=None, attempt=0):
    """
    Train a model on the given images and return the model, trainer, features, and statistics.

    With ``seed_key`` set, torch's global generator is seeded with
    ``training_seed(seed_key, attempt)`` immediately before the model is built, which fixes
    the initial weights and the dropout mask sequence of this run (batches are already
    deterministic). The seed is recorded in ``seed.json`` next to the weights.
    """
    _check_feature_version(model_path, skip_training)
    # Generate or load features
    if (os.path.exists(f'{model_path}/features_cache.pt') and
            os.path.exists(f'{model_path}/test_features_cache.pt') and
            os.path.exists(f'{model_path}/mean_cache.pt') and
            os.path.exists(f'{model_path}/std_cache.pt')):
        # Caches record the CUDA index they were saved from, so a cache written on a
        # multi-GPU host fails to load elsewhere without an explicit map_location.
        features = torch.load(f'{model_path}/features_cache.pt', map_location=device)
        test_features = torch.load(f'{model_path}/test_features_cache.pt', map_location=device)
        m = torch.load(f'{model_path}/mean_cache.pt', map_location=device)
        s = torch.load(f'{model_path}/std_cache.pt', map_location=device)
    else:
        with torch.no_grad(), timed('features'):
            features = generate_features(images, extraction_parameters, True, masks=masks)
            test_features = generate_features(test_images, extraction_parameters, True, masks=test_masks)
            m = features[indices_train].mean(0, keepdim=True)
            s = features[indices_train].std(0, unbiased=False, keepdim=True)
            # A feature can lose all variance once ROAR masking removes enough pixels
            # (28 of 223 did so at 90% removal). Dividing by a zero std turns the whole
            # cache into NaN, which then silently poisons training. Flooring the divisor
            # leaves such features at their centred value of zero instead. The floor is
            # below the smallest std seen on unmasked data (2.3e-6), so it does not
            # alter behaviour for any feature that currently works.
            s = s.clamp_min(1e-6)
            features -= m
            features /= s
            test_features -= m
            test_features /= s
            torch.save(features, f'{model_path}/features_cache.pt')
            torch.save(test_features, f'{model_path}/test_features_cache.pt')
            torch.save(m, f'{model_path}/mean_cache.pt')
            torch.save(s, f'{model_path}/std_cache.pt')
            with open(f'{model_path}/feature_version.json', 'w') as f:
                json.dump({'feature_version': FEATURE_VERSION, 'grey_levels': int(config.grey_levels),
                           'glszm_max_size': int(config.glszm_max_size)}, f)
    feature_count = features.shape[1]
    # Create and train model
    seed = None if seed_key is None else training_seed(seed_key, attempt)
    if seed is not None:
        torch.manual_seed(seed)
    model = get_model(model_type_name, device, feature_count, len(unique_labels))
    model.to(device).to(torch.float)
    model_trainer = ModelTrainer(model, device, features, labels, indices_train, indices_dev,
                                 test_features, test_labels, model_path,
                                 config.train_batch_size)

    if not skip_training:
        with open(f'{model_path}/seed.json', 'w') as f:
            json.dump({'seed_key': seed_key, 'attempt': int(attempt), 'seed': seed,
                       'selection_criterion': config.selection_criterion,
                       'class_weighting': config.class_weighting,
                       'warmup_epochs': int(config.warmup_epochs),
                       'snapshot_epoch': int(config.snapshot_epoch),
                       'dropout': float(config.mlp_dropout),
                       'learning_rate': float(config.learning_rate)}, f)
        started = time.perf_counter()
        model_trainer.train_model()
        report('training', time.perf_counter() - started,
               f'{model_trainer.current_epoch} epochs, '
               f'selected {model_trainer.model_metrics.get("dev", {}).get("epoch", "none")}')
    else:
        model_trainer.model.load_state_dict(
            torch.load(f'{model_path}/weights.pth', map_location=device))

    return model, model_trainer, features, test_features, m, s
