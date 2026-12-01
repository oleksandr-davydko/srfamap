"""Pilot: set the training length by cross-validation inside the training pool, no checkpoint.

Liver's dev set is nine patients, too few to choose a checkpoint, and the warm-up and epoch-40
snapshot only work around that. Here the 46 patients outside the test set are split into
patient-level folds, each fold trains for a fixed number of epochs with no selection, the dev
curves are averaged over the folds, and the epoch where the smoothed mean curve peaks becomes the
training length. The final model trains on all 46 patients for that long and keeps its last
weights, or the mean of its last weights. The test set is read only after the length is fixed.

Features come from the cached trees, so nothing is extracted and no map is made. Each fold is
standardised on its own training patients, as the final models are on all 46.

Arms, each over the same number of seeds, on each split:
    current     the rule in use: warm-up, epoch snapshot, dev MCC, patience (ModelTrainer itself)
    cv          trained on all pool patients for the cross-validated length, last weights
    cv_average  the same run, weights averaged over the last --average-share of the epochs

Read against two questions, fixed before any result:
    stable      the lengths of the CV repeats span at most half their median, on every split
    seed SD     the sd of test MCC over seeds, cv arms against current, within each split

Results: <out>/<tree>/<split>/{curves.csv,lengths.json,seeds.csv} and <out>/summary.csv.

    python -m experiments.diagnostics.inner_cv_pilot --tree $SRFAMAP_RESULTS/liver_logit --splits 6,19 \
        --dataset liver_fatty --data $SRFAMAP_DATA --seed-key liver --out $SRFAMAP_RESULTS/inner_cv_pilot
"""
import argparse
import contextlib
import csv
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from experiments.paths import REPO  # noqa: F401  (puts the repository on sys.path)

from radiomics_saliency import config
from radiomics_saliency.models import get_model
from radiomics_saliency.training import ModelTrainer, training_seed

DEV_SHARE_OF_POOL = 15 / 85     # as statistical_radiomics_saliency_maps.py


def patient_folds(labels, groups, n_folds, seed):
    """(train, dev) image indices per fold: every patient in one dev fold, classes stratified."""
    from sklearn.model_selection import StratifiedGroupKFold
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(labels)), labels, groups))


def fit_scale(features, train):
    """Mean and sd of the training rows, with the floor train_and_evaluate_model uses."""
    return features[train].mean(0, keepdim=True), features[train].std(0, unbiased=False, keepdim=True).clamp_min(1e-6)


def batches_of(indices, batch_size):
    """The batches of ModelTrainer.train_step: in order, unshuffled."""
    return np.array_split(indices, len(indices) // batch_size)


def binary_mcc(predicted, labels):
    """MCC of each row of (E, N) predictions against (N,) labels; 0 when it is undefined."""
    predicted, labels = np.asarray(predicted).astype(bool), np.asarray(labels).astype(bool)
    tp = (predicted & labels).sum(-1).astype(float)
    tn = (~predicted & ~labels).sum(-1).astype(float)
    fp = (predicted & ~labels).sum(-1).astype(float)
    fn = (~predicted & labels).sum(-1).astype(float)
    below = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return np.divide(tp * tn - fp * fn, below, out=np.zeros_like(below), where=below > 0)


def smooth(curve, window):
    """Centred moving mean, the window shrinking at the ends so no epoch is padded."""
    half = window // 2
    return np.array([np.mean(curve[max(0, i - half):i + half + 1]) for i in range(len(curve))])


def pick_length(mean_curve, window, higher_is_better=True):
    """The 1-based epoch where the smoothed mean dev curve peaks."""
    curve = smooth(np.asarray(mean_curve, dtype=float), window)
    return int(np.argmax(curve if higher_is_better else -curve)) + 1


def lengths_stable(lengths):
    """The rule fixed in the docstring: the lengths span at most half their median."""
    return bool(np.ptp(lengths) <= 0.5 * np.median(lengths))


def build(n_features, seed, device):
    torch.manual_seed(seed)
    return get_model('mlp', device, n_features, 2).to(device).to(torch.float)


def train_epoch(model, optimizer, x, y, train, batch_size):
    model.train()
    for batch in batches_of(train, batch_size):
        optimizer.zero_grad()
        F.cross_entropy(model(x[batch]), y[batch]).backward()
        optimizer.step()


def logits_of(model, x):
    model.eval()
    with torch.no_grad():
        return model(x)


def dev_curve(features, labels, train, dev, epochs, seed, device):
    """Dev MCC and loss after every epoch of one fold, nothing selected."""
    m, s = fit_scale(features, train)
    x = ((features - m) / s).to(device)
    y = torch.as_tensor(labels, dtype=torch.long, device=device)
    model = build(x.shape[1], seed, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config.learning_rate))
    predicted, loss = [], []
    for _ in range(epochs):
        train_epoch(model, optimizer, x, y, train, config.train_batch_size)
        logits = logits_of(model, x[dev])
        predicted.append(logits.argmax(1).cpu().numpy())
        loss.append(F.cross_entropy(logits, y[dev]).item())
    return binary_mcc(np.stack(predicted), labels[dev]), np.array(loss)


def train_final(features, labels, test_features, epochs, seed, device, average_share):
    """Train on every row for `epochs`; returns the test logits of the last weights and of the
    mean of the weights after each of the last `average_share` of the epochs."""
    train = np.arange(len(labels))
    m, s = fit_scale(features, train)
    x, x_test = ((features - m) / s).to(device), ((test_features - m) / s).to(device)
    y = torch.as_tensor(labels, dtype=torch.long, device=device)
    model = build(x.shape[1], seed, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config.learning_rate))
    first_averaged = epochs - max(1, round(average_share * epochs)) + 1
    total, count = None, 0
    for epoch in range(1, epochs + 1):
        train_epoch(model, optimizer, x, y, train, config.train_batch_size)
        if epoch >= first_averaged:
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            total = state if total is None else {k: total[k] + state[k] for k in total}
            count += 1
    last = logits_of(model, x_test)
    model.load_state_dict({k: v / count for k, v in total.items()})
    return last, logits_of(model, x_test)


def scores(logits, labels):
    predicted = logits.argmax(1).cpu().numpy()
    return {'mcc': float(binary_mcc(predicted, labels)), 'accuracy': float((predicted == labels).mean()),
            'predicted_positive': float(predicted.mean())}


def current_rule(features, labels, train, dev, test_features, test_labels, seed, device, path):
    """One run of the rule in use, by ModelTrainer itself; its output is discarded."""
    os.makedirs(path, exist_ok=True)
    model = build(features.shape[1], seed, device)
    trainer = ModelTrainer(model, device, features, labels, train, dev, test_features, test_labels,
                           path, config.train_batch_size)
    with open(os.devnull, 'w') as null, contextlib.redirect_stdout(null), contextlib.redirect_stderr(null):
        trainer.train_model()
    return trainer.model_metrics['dev'], trainer.model_metrics['test']


def load_split(tree, dataset, data, split, device):
    """The cached features of a split and its labels, patients and train/dev rows, drawn the way
    statistical_radiomics_saliency_maps.py draws them (patient-grouped, --resample-heldout)."""
    from sklearn.model_selection import train_test_split
    from data.datasets import load_dataset_with_heldout_test
    _, pool_labels, _, test_labels, _, groups = load_dataset_with_heldout_test(dataset, data, heldout_seed=split)
    pool_labels, test_labels = np.asarray(pool_labels).reshape(-1), np.asarray(test_labels).reshape(-1)
    unique, first = np.unique(groups, return_index=True)
    _, dev_groups = train_test_split(unique, test_size=DEV_SHARE_OF_POOL, random_state=split,
                                     stratify=pool_labels[first])
    is_dev = np.isin(groups, dev_groups)
    rows = np.arange(len(pool_labels))

    def cached(name):
        return torch.load(f'{tree}/{split}/{name}', map_location=device)

    features, test_features = cached('features_cache.pt'), cached('test_features_cache.pt')
    if len(features) != len(pool_labels) or len(test_features) != len(test_labels):
        raise ValueError(f'split {split}: the cached features do not match the drawn pool')
    return dict(standard=features, standard_test=test_features, mean=cached('mean_cache.pt'), std=cached('std_cache.pt'),
                labels=pool_labels, test_labels=test_labels, groups=np.asarray(groups), train=rows[~is_dev], dev=rows[is_dev])


def check_reported_model(tree, split, s, device):
    """The saved model on the drawn test labels must give the reported test MCC, which proves the
    split was rebuilt correctly."""
    model = build(s['standard'].shape[1], 0, device)
    model.load_state_dict(torch.load(f'{tree}/{split}/weights.pth', map_location=device))
    found = scores(logits_of(model, s['standard_test'].float()), s['test_labels'])['mcc']
    with open(f'{tree}/{split}/test.json') as f:
        reported = json.load(f)['mcc']
    if abs(found - reported) > 1e-6:
        raise ValueError(f'split {split}: saved model gives MCC {found}, reported {reported}')
    return reported


def cross_validate(s, split, args, device, out):
    """The dev curves of every repeat and fold, and the lengths they give."""
    raw = (s['standard'] * s['std'] + s['mean']).cpu()
    mcc, loss, per_fold = [], [], []
    for repeat in range(args.repeats):
        folds = patient_folds(s['labels'], s['groups'], args.folds, repeat)
        for fold, (train, dev) in enumerate(folds):
            seed = training_seed(f'inner_cv/{args.seed_key}/{split}/r{repeat}f{fold}')
            a, b = dev_curve(raw, s['labels'], train, dev, args.max_epochs, seed, device)
            mcc.append(a)
            loss.append(b)
            per_fold.append(pick_length(a, args.window))
            print(f'split {split} repeat {repeat} fold {fold}: dev patients {len(np.unique(s["groups"][dev]))}, '
                  f'peak epoch {per_fold[-1]}, mean-curve MCC at it {smooth(a, args.window)[per_fold[-1] - 1]:.3f}', flush=True)
    mcc, loss = np.stack(mcc), np.stack(loss)
    per_repeat = [pick_length(mcc[r * args.folds:(r + 1) * args.folds].mean(0), args.window) for r in range(args.repeats)]
    result = dict(length=pick_length(mcc.mean(0), args.window), length_by_loss=pick_length(loss.mean(0), args.window, False),
                  per_repeat=per_repeat, per_fold=per_fold, stable=lengths_stable(per_repeat),
                  at_budget=pick_length(mcc.mean(0), args.window) >= args.max_epochs - args.window // 2)
    with open(f'{out}/lengths.json', 'w') as f:
        json.dump(result, f, indent=1)
    with open(f'{out}/curves.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['epoch', 'mean_mcc', 'sd_mcc', 'smoothed_mcc', 'mean_loss'])
        for i, row in enumerate(zip(mcc.mean(0), mcc.std(0, ddof=1), smooth(mcc.mean(0), args.window), loss.mean(0)), 1):
            w.writerow([i, *[f'{v:.5f}' for v in row]])
    return result


def run_split(split, args, device):
    out = f'{args.out}/{os.path.basename(os.path.normpath(args.tree))}/{split}'
    os.makedirs(out, exist_ok=True)
    s = load_split(args.tree, args.dataset, args.data, split, device)
    print(f'split {split}: reported test MCC {check_reported_model(args.tree, split, s, device):.3f}, '
          f'{len(np.unique(s["groups"]))} pool patients, {len(s["labels"])} pool images', flush=True)
    length = cross_validate(s, split, args, device, out)
    print(f'split {split}: {length}', flush=True)

    # The test set is read from here on, with the length already written to disk.
    raw = (s['standard'] * s['std'] + s['mean']).cpu()
    raw_test = (s['standard_test'] * s['std'] + s['mean']).cpu()
    rows = []
    for attempt in range(args.first_attempt, args.first_attempt + args.seeds):
        seed = training_seed(f'{args.seed_key}/{split}', attempt)
        dev_metrics, test_metrics = current_rule(s['standard'], s['labels'], s['train'], s['dev'], s['standard_test'],
                                                 s['test_labels'], seed, device, f'{out}/current_scratch')
        rows.append(dict(arm='current', attempt=attempt, epochs=dev_metrics['epoch'], mcc=test_metrics['mcc'],
                         accuracy=test_metrics['accuracy'], predicted_positive=None))
        seed = training_seed(f'inner_cv/{args.seed_key}/{split}/final', attempt)
        last, averaged = train_final(raw, s['labels'], raw_test, length['length'], seed, device, args.average_share)
        rows.append(dict(arm='cv', attempt=attempt, epochs=length['length'], **scores(last, s['test_labels'])))
        rows.append(dict(arm='cv_average', attempt=attempt, epochs=length['length'], **scores(averaged, s['test_labels'])))
        print(f'split {split} attempt {attempt}: ' + ' '.join(f'{r["arm"]} {r["mcc"]:.3f}' for r in rows[-3:]), flush=True)
    with open(f'{out}/seeds.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return [dict(split=split, arm=arm, n_seeds=len(v), mean_mcc=np.mean(v), sd_mcc=np.std(v, ddof=1),
                 collapsed=int(sum(abs(x) < 1e-9 for x in v)), length=length['length'], stable=length['stable'])
            for arm in ('current', 'cv', 'cv_average') for v in [[r['mcc'] for r in rows if r['arm'] == arm]]]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--tree', required=True, help='Result tree holding <split>/features_cache.pt')
    parser.add_argument('--splits', default='6,19')
    parser.add_argument('--dataset', default='liver_fatty')
    parser.add_argument('--data', required=True)
    parser.add_argument('--seed-key', required=True, help='The seed key of the tree in seed.json, e.g. liver')
    parser.add_argument('--out', required=True)
    parser.add_argument('--folds', type=int, default=5)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--max-epochs', type=int, default=600)
    parser.add_argument('--window', type=int, default=21, help='Epochs in the moving mean of a dev curve')
    parser.add_argument('--seeds', type=int, default=10)
    parser.add_argument('--first-attempt', type=int, default=2, help='Attempt 2 is the reported model')
    parser.add_argument('--average-share', type=float, default=0.2)
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()
    args.tree, args.data, args.out = (os.path.expanduser(p) for p in (args.tree, args.data, args.out))

    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    # The settings of the reported liver models, from seed.json and the job's command line.
    config.device = device
    config.mlp_hidden_size, config.mlp_hidden_layers, config.mlp_dropout = 128, 4, 0.5
    config.train_batch_size, config.learning_rate = 60, 1e-4
    config.warmup_epochs, config.snapshot_epoch = 110, 40
    config.selection_criterion, config.class_weighting = 'mcc', 'none'

    summary = [row for split in (int(x) for x in args.splits.split(',')) for row in run_split(split, args, device)]
    os.makedirs(args.out, exist_ok=True)
    with open(f'{args.out}/summary.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    for row in summary:
        print(row)


if __name__ == '__main__':
    main()
