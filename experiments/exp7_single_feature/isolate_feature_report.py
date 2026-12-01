"""Report of the isolated-feature SRFAMap experiment (2026-11-11): absolute KAR 10% test MCC
per cell with n, maps isolated to each image's own rank-1 feature vs the reported whole-model SRFAMap maps of the same
split (same base model, same retrain seeds); completeness of both map sets; per-image Spearman
between the isolated and the whole-model test map. Writes single_feature_results/report.md.

    python -m experiments.exp7_single_feature.isolate_feature_report
"""
import json, os
import numpy as np
from scipy.stats import spearmanr

from experiments.paths import RESULTS

ROOT = f'{RESULTS}/single_feature_results'
TREE = 'liver_masked_logit'
pick = json.load(open(f'{ROOT}/pick.json'))
NORMAL = f'{ROOT}/base/results_{TREE}/{TREE}/0'
ISO = f'{ROOT}/results_{TREE}_iso_rank1/{TREE}/0'
CELLS = (('top', 'keep_postop_p10'), ('random', 'keep_random-control_p10'), ('bottom', 'keep_least-attributed_p10'))
N = pick['n_test']


def mcc(path):
    return json.load(open(path))['mcc'] if os.path.exists(path) else None


def fmt(x):
    return 'missing' if x is None else f'{x:.3f}'


def completeness(d):
    c = json.load(open(f'{d}/completeness.json'))
    return (f'median rel. error {c["median_relative_error"]:.4f}, p90 {c["p90_relative_error"]:.4f}, '
            f'n {c["sample_size"]}, non-finite {c["non_finite_images"]}')


lines = [f'# Isolated-feature SRFAMap, liver_masked split 0', '',
         'Each image is explained through its own rank-1 feature (the others held at its own values). '
         'Most frequent rank-1 features, train count (test count): ' +
         ', '.join(f'`{t["name"]}` [{t["k"]}] {t["count"]} ({t["test_count"]})' for t in pick['top5_train']) +
         f'; n train {pick["n_train"]}, n test {pick["n_test"]}.',
         f'Base model (223 features, not retrained): test MCC {fmt(mcc(f"{NORMAL}/test.json"))}, n {N}.', '',
         f'## KAR 10%, absolute test MCC (n = {N} per cell)', '',
         '| strategy | whole-model SRFAMap | isolated to own rank 1 |', '|---|---|---|']
for label, cond in CELLS:
    lines.append(f'| {label} | {fmt(mcc(f"{NORMAL}/{cond}/test.json"))} | {fmt(mcc(f"{ISO}/{cond}/test.json"))} |')
lines += ['', '## Completeness', '', f'- whole-model: {completeness(NORMAL)}', f'- isolated: {completeness(ISO)}']
a, b = np.load(f'{NORMAL}/maps/test_saliency_raw.npy'), np.load(f'{ISO}/maps/test_saliency_raw.npy')
rho = []
for x, y in zip(a, b):
    roi = x != 0
    roi |= y != 0
    if roi.sum() > 2 and np.ptp(x[roi]) > 0 and np.ptp(y[roi]) > 0:
        rho.append(spearmanr(x[roi], y[roi])[0])
rho = np.array(rho)
lines += ['', '## Isolated vs whole-model test map (per-image Spearman over attributed pixels)', '',
          f'n {len(rho)}, median {np.median(rho):.3f}, IQR {np.percentile(rho, 25):.3f} to {np.percentile(rho, 75):.3f}']
open(f'{ROOT}/report.md', 'w').write('\n'.join(lines) + '\n')
print('\n'.join(lines))
