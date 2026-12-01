"""Glyph-outside-the-liver test across splits and IG references: one row per split and reference.

Reads the trees of run_shortcut_local.py (plain = first pool image, stratified, noise) and writes
<results>/shortcut_results/reference_summary_<entry>.csv, then prints absolute values per reference with n. Glyph
columns are over the images carrying a glyph; count_mcc is the best MCC of a threshold on the
pixels a mask leaves, tuned on the test set, so an optimistic bound on what mask size alone gives.

    python -m experiments.exp3_planted_shortcut.shortcut_reference_summary [entry]
"""
import csv
import json
import os
import sys

import numpy as np
from sklearn.metrics import matthews_corrcoef
from sklearn.model_selection import train_test_split

from experiments.paths import DATA, RESULTS
from data.datasets import load_dataset_with_heldout_test, SHORTCUT_VALUE

ENTRY = sys.argv[1] if len(sys.argv) > 1 else 'liver_masked_shortcut16fatty1out'
DN = 'liver_fatty_' + ENTRY.removeprefix('liver_')
ROOT = f'{RESULTS}/shortcut_results'
TREES = {'plain': f'results_{ENTRY}', 'stratified': f'results_{ENTRY}_ref_stratified', 'noise': f'results_{ENTRY}_ref_noise'}
NUMERIC = ('kar_mcc', 'roar_mcc', 'glyph_pos', 'tissue_pos', 'glyph_pct', 'glyph_left_kar', 'glyph_left_roar',
           'count_mcc_kar', 'count_mcc_roar', 'completeness_median')


def pool_reference(train_images, train_labels, groups, split):
    """Label and glyph pixels of the first pool image: the split's plain reference. Repeats the
    CLI's patient-grouped dev split and set_baseline_pool's seeded draw."""
    labels = train_labels.reshape(-1)
    unique, first = np.unique(groups, return_index=True)
    _, dev = train_test_split(unique, test_size=15 / 85, random_state=split, stratify=labels[first])
    train = np.flatnonzero(~np.isin(groups, dev))
    first_image = train[np.random.default_rng(0).choice(len(train), size=min(64, len(train)), replace=False)[0]]
    return int(labels[first_image]), int((train_images[first_image] == SHORTCUT_VALUE).sum())


def count_mcc(left, y):
    """Best |MCC| of a threshold on the pixels left, either direction."""
    return max(abs(matthews_corrcoef(y, left > t)) for t in np.unique(left))


def mcc(path):
    with open(path) as f:
        return float(json.load(f)['mcc'])


def row(split, reference, d, images, y):
    saliency = np.load(f'{d}/maps/test_saliency_raw.npy').astype(np.float64)
    kar = np.load(f'{d}/keep_postop_p10/modified_test_images.npy').reshape(images.shape)
    roar = np.load(f'{d}/retrained_postop_p10/modified_test_images.npy').reshape(images.shape)
    glyph_pos, tissue_pos, glyph_pct = [], [], []
    marked = [i for i in range(len(images)) if (images[i] == SHORTCUT_VALUE).any()]
    for i in marked:
        glyph, tissue, a = images[i] == SHORTCUT_VALUE, images[i] > 0, saliency[i]
        glyph_pos.append((a[glyph] > 0).mean())
        tissue_pos.append((a[tissue & ~glyph] > 0).mean())
        glyph_pct.append((a[tissue & ~glyph][None, :] < a[glyph][:, None]).mean())
    with open(f'{d}/completeness.json') as f:
        completeness = json.load(f)['median_relative_error']
    left_kar, left_roar = (kar > 0).sum((1, 2)), (roar > 0).sum((1, 2))
    return {'split': split, 'reference': reference, 'n_test': len(y), 'n_marked': len(marked), 'base_mcc': mcc(f'{d}/test.json'),
            'kar_mcc': mcc(f'{d}/keep_postop_p10/test.json'), 'roar_mcc': mcc(f'{d}/retrained_postop_p10/test.json'),
            'glyph_pos': np.mean(glyph_pos), 'tissue_pos': np.mean(tissue_pos), 'glyph_pct': np.mean(glyph_pct),
            'glyph_left_kar': (kar[marked] == SHORTCUT_VALUE).sum((1, 2)).mean(),
            'glyph_left_roar': (roar[marked] == SHORTCUT_VALUE).sum((1, 2)).mean(),
            'kar_px_healthy': left_kar[y == 0].mean(), 'kar_px_fatty': left_kar[y == 1].mean(),
            'roar_px_healthy': left_roar[y == 0].mean(), 'roar_px_fatty': left_roar[y == 1].mean(),
            'count_mcc_kar': count_mcc(left_kar, y), 'count_mcc_roar': count_mcc(left_roar, y),
            'completeness_median': completeness}


def main():
    rows, plain_reference = [], {}
    splits = sorted(int(s) for s in os.listdir(f'{ROOT}/{TREES["plain"]}/{ENTRY}') if s.isdigit())
    for split in splits:
        train_images, train_labels, images, y, _, groups = load_dataset_with_heldout_test(DN, DATA, split)
        y = np.asarray(y).ravel()
        plain_reference[split] = pool_reference(train_images, train_labels, groups, split)
        for reference, tree in TREES.items():
            d = f'{ROOT}/{tree}/{ENTRY}/{split}'
            if os.path.exists(f'{d}/retrained_postop_p10/test.json'):
                rows.append({**row(split, reference, d, images, y), 'plain_reference_label': plain_reference[split][0],
                             'plain_reference_glyph_px': plain_reference[split][1]})
            else:
                print(f'split {split} {reference}: incomplete, skipped')
    with open(f'{ROOT}/reference_summary_{ENTRY}.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('plain reference per split (label, glyph px):', plain_reference)
    for r in rows:
        print(f'split {r["split"]:2d} {r["reference"]:10s} base {r["base_mcc"]:.3f} KAR {r["kar_mcc"]:.3f} ROAR {r["roar_mcc"]:.3f}'
              f' | glyph pos {r["glyph_pos"]:.3f} pct {r["glyph_pct"]:.3f} left KAR {r["glyph_left_kar"]:.1f} ROAR {r["glyph_left_roar"]:.1f}'
              f' | count MCC {r["count_mcc_kar"]:.2f}/{r["count_mcc_roar"]:.2f} | completeness {r["completeness_median"]:.2f}')
    for reference in TREES:
        chosen = [r for r in rows if r['reference'] == reference]
        if chosen:
            print(f'{reference} (n={len(chosen)} splits): ' + ', '.join(
                f'{k} {np.mean([r[k] for r in chosen]):.3f} ± {np.std([r[k] for r in chosen], ddof=1) if len(chosen) > 1 else float("nan"):.3f}'
                for k in NUMERIC))


if __name__ == '__main__':
    main()
