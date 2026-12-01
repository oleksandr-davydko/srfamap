"""Pick the feature of the isolated-feature SRFAMap experiment (2026-11-11): the global feature
that is RFAM rank 1 on the most TRAINING images of a split's base model.

Rank 1 is recomputed per image exactly as SaliencyMapGenerator.rank_activation_features does
it (captum IG of the bare MLP over the standardised features, predicted class,
config.activation_ig_steps, zero baseline, then select_feature_indices), because the
*_activation_top_features.csv files hold names only and those are ambiguous (e.g. glcm Contrast
exists in all five GLCM configs). The train rows are the split's own (patient-grouped draw of
statistical_radiomics_saliency_maps.py with random_state = split), so the test set does not
take part in the choice; test counts are reported alongside. Writes pick.json next to --out.

    python -m experiments.exp7_single_feature.single_feature_pick --split-dir <tree>/<split> --out <dir>
"""
import argparse
import collections
import json
import os

import numpy as np
import pandas as pd
import torch
from captum.attr import IntegratedGradients
from sklearn.model_selection import train_test_split

from experiments.paths import DATA
from radiomics_saliency import config                                   # noqa: E402
config.device = torch.device('cpu')
config.mlp_hidden_size, config.mlp_hidden_layers = 128, 4               # pipeline.command() settings
from data.datasets import load_dataset_with_heldout_test                # noqa: E402
from radiomics_saliency.engines.saliency_engine import global_feature_table, select_feature_indices  # noqa: E402
from radiomics_saliency.models import get_model                         # noqa: E402
from radiomics_saliency.steps.features import build_extraction_parameters  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--split-dir', required=True)
p.add_argument('--out', required=True)
p.add_argument('--split', type=int, default=0)
p.add_argument('--dataset', default='liver_fatty_masked')
p.add_argument('--data', default=DATA)
args = p.parse_args()
D = args.split_dir

if os.path.exists(f'{D}/folds.json'):
    rows = json.load(open(f'{D}/folds.json'))
    train_rows = np.array(rows['train_rows'])
    pool_labels = None
else:
    # statistical_radiomics_saliency_maps.py, --resample-heldout: heldout_seed = split, then a
    # patient-grouped 15/85 dev draw with random_state = split
    images, pool_labels, test_images, test_labels, _, groups = load_dataset_with_heldout_test(
        args.dataset, args.data, args.split)
    flat = np.asarray(pool_labels).reshape(-1)
    unique_groups, first_seen = np.unique(groups, return_index=True)
    _, dev_groups = train_test_split(unique_groups, test_size=15 / 85, random_state=args.split,
                                     stratify=flat[first_seen])
    train_rows = np.arange(len(flat))[~np.isin(groups, dev_groups)]

features = torch.load(f'{D}/features_cache.pt', map_location='cpu').to(torch.float)
test_features = torch.load(f'{D}/test_features_cache.pt', map_location='cpu').to(torch.float)
assert pool_labels is None or len(pool_labels) == features.shape[0], 'pool size differs from the cache'
model = get_model('mlp', config.device, features.shape[1], 2)
model.load_state_dict(torch.load(f'{D}/weights.pth', map_location='cpu'))
model.to(torch.float).eval()
ig = IntegratedGradients(model)
cfgs = build_extraction_parameters(256)       # liver width; names and order do not depend on it
table = global_feature_table(cfgs)


def rank1(x):
    with torch.no_grad():
        pred = model(x).argmax(1)
    out = []
    for i in range(x.shape[0]):
        attr = ig.attribute(x[i:i + 1], target=[int(pred[i])], n_steps=config.activation_ig_steps)
        out.append(select_feature_indices(attr, [1])[0])
    return np.array(out)


train_r1 = rank1(features[train_rows])
test_r1 = rank1(test_features)
counts = collections.Counter(train_r1.tolist())
test_counts = collections.Counter(test_r1.tolist())
k, n_k = counts.most_common(1)[0]


def name(i):
    method, feature, _ = table[i]
    return f'{method} {feature}'


# configuration index of k: config c holds the features after config c-1's
start = 0
for c, (method, settings) in enumerate(cfgs):
    stop = start + len([t for t in global_feature_table([(method, settings)])])
    if start <= k < stop:
        break
    start = stop

csv = f'{D}/maps/train_activation_top_features.csv'
csv_check = None
if os.path.exists(csv):
    top1 = pd.read_csv(csv, sep=';')['Top1']
    csv_check = {'rows': int(len(top1)), 'rows_match_train': int(len(top1)) == len(train_rows),
                 'csv_mode': top1.value_counts().index[0], 'csv_mode_count': int(top1.value_counts().iloc[0]),
                 'agree_by_name': float(np.mean(top1.to_numpy() == np.array([name(i) for i in train_r1])))
                 if len(top1) == len(train_rows) else None}

result = {
    'split_dir': D, 'split': args.split, 'activation_ig_steps': int(config.activation_ig_steps),
    'k': int(k), 'name': name(k), 'config_index': c, 'config': [cfgs[c][0], {kk: str(v) for kk, v in cfgs[c][1].items()}],
    'train_rank1_count': int(n_k), 'n_train': int(len(train_rows)),
    'test_rank1_count': int(test_counts.get(k, 0)), 'n_test': int(len(test_r1)),
    'top5_train': [{'k': int(i), 'name': name(i), 'count': int(n), 'test_count': int(test_counts.get(i, 0))}
                   for i, n in counts.most_common(5)],
    'csv_check': csv_check,
}
os.makedirs(args.out, exist_ok=True)
json.dump(result, open(f'{args.out}/pick.json', 'w'), indent=1)
print(json.dumps(result, indent=1))
