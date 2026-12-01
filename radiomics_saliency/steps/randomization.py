"""Model randomization test (Adebayo et al. 2018) of the SRFAMap, on the test set only.

The trained model predicts the test images, its weights are replaced in memory by a fresh
random initialisation (every layer's reset_parameters(), the draw training itself starts
from), and SRFAMaps are generated with the random model for the labels the trained model
predicted. Features, normalisation, baseline and IG settings stay as they were, so only
the weights differ from maps/test_saliency_raw.npy. A map that depends on what the model
learned should stop resembling that map;
experiments/exp4_model_randomisation/model_randomization_compare.py scores this.

Before randomizing, the first ``check_images`` maps are regenerated with the trained weights
and must reproduce the cached ones (``min_reproduction_r``), so a difference found later
cannot come from a mismatch of settings. weights.pth and the cached maps are never written:
the random maps go to <randomization_dir>/<tree>/<split>/, default <model_path>/randomization.
"""
import json
import os

import numpy as np
import torch

from radiomics_saliency import config
from radiomics_saliency.engines.saliency_engine import check_saliency_cache, saliency_settings
from radiomics_saliency.training import base_seed_key, training_seed


def weight_seed(model_path):
    """The seed config.randomize_weights gives the split at ``model_path``: None when off, the
    int itself, or with 'split' a seed of the split's own, hashed from '<tree>/<split>' like the
    training seeds (one random network shared by every split would make the splits one draw)."""
    value = config.randomize_weights
    if value is None:
        return None
    if value == 'split':
        return training_seed(f'{base_seed_key(model_path)}/random_weights')
    return int(value)


def apply_random_weights(model, model_trainer, model_path, seed):
    """Re-initialise ``model`` in place for random-weight maps (config.randomize_weights) and
    write <model_path>/random_weights.json: the seed, the layers reset and the random model's
    test MCC. Call it after the trained model's predictions are taken; weights.pth is untouched."""
    layers = randomize_weights(model, seed)
    model.eval()
    _, random_metrics, _ = model_trainer.eval_test_model()
    record = {'random_weights_seed': int(seed), 'layers_reset': layers, 'random_test_mcc': float(random_metrics['mcc'])}
    with open(f'{model_path}/random_weights.json', 'w') as f:
        json.dump(record, f, indent=2)
    print(f'Random weights for the maps ({layers} layers, seed {seed}): test MCC {record["random_test_mcc"]:.4f}')
    return record


def randomize_weights(model, seed):
    """Re-initialise every layer in place from ``seed``; returns how many were reset."""
    torch.manual_seed(seed)
    reset = 0
    for module in model.modules():
        if hasattr(module, 'reset_parameters'):
            module.reset_parameters()
            reset += 1
    if reset == 0:
        raise RuntimeError('no layer of the model has reset_parameters(): nothing was randomized')
    return reset


def output_dir(model_path, randomization_dir=None):
    if not randomization_dir:
        return f'{model_path}/randomization'
    split_path = os.path.normpath(model_path)
    return os.path.join(randomization_dir, os.path.basename(os.path.dirname(split_path)), os.path.basename(split_path))


def run(images_test, predicted_labels_test, saliency_map_generator, model_trainer, model_path, *,
        randomization_seed=0, randomization_dir=None, check_images=8, min_reproduction_r=0.99,
        saliency_batch_size=4, saliency_n_steps=32, **kwargs):
    """Writes test_saliency_random_seed<seed>.npy and its meta json; returns the maps."""
    generator = saliency_map_generator
    labels = np.asarray(predicted_labels_test).reshape(-1)
    settings = saliency_settings(saliency_n_steps, generator.attribution_mode, generator.eg_samples,
                                 getattr(generator, 'eg_baseline_offset', 0),
                                 getattr(generator, 'share_attributions', False),
                                 getattr(generator, 'ig_reference', None))
    cached_path = f'{model_path}/maps/test_saliency_raw.npy'
    check_saliency_cache(cached_path, settings)
    cached = np.load(cached_path)
    if cached.shape[0] != len(labels):
        raise RuntimeError(f'{cached_path} holds {cached.shape[0]} maps for {len(labels)} test images')

    generator.model.eval()
    n = min(int(check_images), len(labels))
    again = generator.generate_saliency_maps(images_test[:n], labels[:n], n_steps=saliency_n_steps,
                                             batch_size=saliency_batch_size)
    reproduction_r = float(np.corrcoef(again.ravel(), cached[:n].ravel())[0, 1])
    print(f'Trained maps reproduced: r = {reproduction_r:.6f} over {n} images')
    if not reproduction_r >= min_reproduction_r:
        raise RuntimeError(f'the trained maps were not reproduced (r = {reproduction_r:.4f}): '
                           f'settings differ from those of {cached_path}, nothing was randomized')

    layers = randomize_weights(generator.model, randomization_seed)
    generator.model.eval()
    random_predicted, random_metrics, _ = model_trainer.eval_test_model()
    agreement = float((np.asarray(random_predicted).reshape(-1) == labels).mean())
    print(f'Random weights ({layers} layers, seed {randomization_seed}): test MCC '
          f'{random_metrics["mcc"]:.4f}, agreement with the trained predictions {agreement:.4f}')

    maps = generator.generate_saliency_maps(images_test, labels, n_steps=saliency_n_steps,
                                            batch_size=saliency_batch_size)
    directory = output_dir(model_path, randomization_dir)
    os.makedirs(directory, exist_ok=True)
    path = f'{directory}/test_saliency_random_seed{int(randomization_seed)}.npy'
    np.save(path, maps)
    with open(os.path.splitext(path)[0] + '_meta.json', 'w') as f:
        json.dump({**settings, 'randomization_seed': int(randomization_seed), 'layers_reset': layers,
                   'reproduction_r': reproduction_r, 'check_images': n, 'random_test_mcc': float(random_metrics['mcc']),
                   'agreement_with_trained_predictions': agreement}, f, indent=2)
    print(f'wrote {path}')
    return maps
