"""Fragmentation of the ROAR removed sets (robustness check: removal-set fragmentation). Mask statistics only, no retraining.

For each variant, split, map, share and selection, the test-image ROAR mask is rebuilt with the
pipeline's own selector (build_high_saliency_exclusion_masks with percentile = 100 - share,
invert=False, and the roar_config random_seed 0, as in retrained_*_<sign>_p<share>/roar_config.json).
Per image:
  - removed set: number of 8-connected components, mean run length of removed pixels along rows;
  - remaining tissue (tissue = image > 0, minus the removed set): the same two statistics.
Each rebuilt mask's total pixel count is checked against that condition's roar_config.json
test_pixels_removed (when the condition was run).

Maps: SRFAMap (IG saliency), AMM1-3 (sliding rs_bw1_r3 ranks 1-3), PAMM1 (patch Vuong vuong_p7 rank 1).
Selections: postop (map top) and random-control (the size-matched random draw of the same condition).

Run from the repository root, CPU only (result trees under $SRFAMAP_RESULTS, datasets under $SRFAMAP_DATA):
  python -m experiments.diagnostics.fragmentation_stats --out $SRFAMAP_RESULTS/robustness_checks/fragmentation \\
      --shares 10 --signs postop --methods SRFAMap,AMM1,AMM2,AMM3          # the first run (flat output)
  ... --out $SRFAMAP_RESULTS/robustness_checks/fragmentation/shares --shares 10,30,50,70,90 --signs postop,random-control \\
      --methods SRFAMap,AMM1,AMM2,AMM3
  ... --out $SRFAMAP_RESULTS/robustness_checks/fragmentation/p100 --shares 100 --signs postop,random-control --methods SRFAMap,PAMM1
Outputs per (share, sign) in <out>/p<share>_<sign>/: per_image.csv, per_split.csv, summary.json
(medians/IQR, paired Wilcoxon of SRFAMap vs each other map over per-split means); with --flat and a single
(share, sign) they go straight into <out>. With both signs, <out>/p<share>_top_vs_random.json holds per-map
top-minus-random differences over splits (median/IQR, Wilcoxon).
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
from scipy import ndimage, stats

from experiments.paths import DATA, RESULTS
from data.datasets import load_dataset_with_heldout_test
from radiomics_saliency.engines.rfam_engine import load_rank_cache
from radiomics_saliency.engines.selection import build_high_saliency_exclusion_masks
from radiomics_saliency.preprocessing import quantise_grey_levels

ROOT = RESULTS
# tree -> (dataset name, pool_splits, pool_subsample, pool_balance, grey levels); as in pipeline_thesis.json
VARIANTS = {
    'liver_logit': ('liver_fatty', False, 0, False, 256),
    'liver_masked_logit': ('liver_fatty_masked', False, 0, False, 256),
    'raw_tuberculosis_logit': ('raw_tuberculosis', False, 0, False, 256),
    'tuberculosis_masked_logit': ('tuberculosis', False, 0, False, 256),
    'kermany_pneumonia_gl64': ('kermany_pneumonia', False, 0, False, 64),
    'bloodmnist_pool_gl64': ('medmnist_blood', True, 4000, True, 64),
}
MAPS = {   # map -> (test map file, condition-dir label between 'retrained_' and the sign)
    'SRFAMap': ('test_saliency_raw.npy', ''),
    'AMM1': ('test_activation_rank1_rs_bw1_r3_raw.npy', 'rfam1_rs_bw1_r3_'),
    'AMM2': ('test_activation_rank2_rs_bw1_r3_raw.npy', 'rfam2_rs_bw1_r3_'),
    'AMM3': ('test_activation_rank3_rs_bw1_r3_raw.npy', 'rfam3_rs_bw1_r3_'),
    'PAMM1': ('test_activation_rank1_vuong_p7_binary.npy', 'rfam1_vuong_p7_'),
}
STATS = ('removed_components', 'removed_mean_run', 'remaining_components', 'remaining_mean_run')
EIGHT = np.ones((3, 3), dtype=bool)


def mean_row_run(mask):
    """Mean length of horizontal runs of True pixels; NaN for an empty mask."""
    m = np.pad(mask.astype(np.int8), ((0, 0), (1, 1)))
    d = np.diff(m, axis=1)
    starts, ends = np.nonzero(d == 1), np.nonzero(d == -1)
    if starts[0].size == 0:
        return float('nan')
    return float((ends[1] - starts[1]).mean())


def image_stats(removed, tissue):
    remaining = tissue & ~removed
    return (ndimage.label(removed, structure=EIGHT)[1], mean_row_run(removed),
            ndimage.label(remaining, structure=EIGHT)[1], mean_row_run(remaining))


def iqr(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not x.size:
        return {'median': None, 'q1': None, 'q3': None, 'n': 0}
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    return {'median': float(med), 'q1': float(q1), 'q3': float(q3), 'n': int(x.size)}


def paired(a, b):
    """Wilcoxon of a vs b over the splits both have finite (dicts split -> value)."""
    pairs = [(a[s], b[s]) for s in a if s in b and np.isfinite(a[s]) and np.isfinite(b[s])]
    if len(pairs) < 5:
        return {'n_splits': len(pairs)}
    x, y = np.array(pairs).T
    d = x - y
    out = {'n_splits': len(pairs), 'median_diff': float(np.median(d)), 'diff_iqr': iqr(d)}
    if np.any(d != 0):
        res = stats.wilcoxon(x, y)
        out.update(statistic=float(res.statistic), p=float(res.pvalue))
    return out


def label(share, sign):
    return f'p{share:g}_{sign}'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--variants', default=','.join(VARIANTS))
    p.add_argument('--splits', default=','.join(map(str, range(20))))
    p.add_argument('--shares', default='10')
    p.add_argument('--signs', default='postop')
    p.add_argument('--methods', default='SRFAMap,AMM1,AMM2,AMM3')
    p.add_argument('--flat', action='store_true', help='single (share, sign): write straight into --out')
    a = p.parse_args()
    variants, methods = a.variants.split(','), a.methods.split(',')
    splits = [int(s) for s in a.splits.split(',')]
    shares = [float(s) for s in a.shares.split(',')]
    signs = a.signs.split(',')
    combos = [(sh, sg) for sh in shares for sg in signs]
    if a.flat and len(combos) != 1:
        raise SystemExit('--flat needs exactly one share and one sign')
    per_image = {c: [] for c in combos}
    per_split = {c: [] for c in combos}
    checks = {c: [] for c in combos}

    for tree in variants:
        dn, pool, sub, bal, levels = VARIANTS[tree]
        for s in splits:
            loaded = load_dataset_with_heldout_test(dn, DATA, heldout_seed=s, pool_splits=pool,
                                                    pool_subsample=sub if pool else 0, pool_balance=bal)
            test_images = loaded[2]
            if levels != 256:
                test_images = quantise_grey_levels(test_images, levels)
            tissue_all = np.asarray(test_images) > 0
            if tissue_all.ndim == 4:
                tissue_all = tissue_all.any(axis=-1)
            for method in methods:
                fname, cond_label = MAPS[method]
                path = f'{ROOT}/{tree}/{s}/maps/{fname}'
                maps = np.load(path) if method == 'SRFAMap' else load_rank_cache(path)
                for share, sign in combos:
                    masks = build_high_saliency_exclusion_masks(test_images, maps, percentile=100 - share, sign=sign,
                                                                invert=False, seed=0).astype(bool)
                    if masks.ndim == 4:
                        masks = masks.any(axis=-1)
                    cfg_path = f'{ROOT}/{tree}/{s}/retrained_{cond_label}{sign}_p{share:g}/roar_config.json'
                    expected = json.load(open(cfg_path))['test_pixels_removed'] if os.path.exists(cfg_path) else None
                    checks[(share, sign)].append({'tree': tree, 'split': s, 'method': method, 'rebuilt': int(masks.sum()),
                                                  'roar_config': expected,
                                                  'match': None if expected is None else int(masks.sum()) == expected})
                    rows = [image_stats(masks[i], tissue_all[i]) for i in range(masks.shape[0])]
                    per_image[(share, sign)] += [[tree, s, method, i, *r] for i, r in enumerate(rows)]
                    per_split[(share, sign)].append([tree, s, method, len(rows), *np.nanmean(np.array(rows, float), axis=0)])
            print(f'{tree} split {s} done', flush=True)

    def split_means(rows, tree, method, k):
        return {r[1]: r[4 + k] for r in rows if r[0] == tree and r[2] == method}

    for share, sign in combos:
        out = a.out if a.flat else f'{a.out}/{label(share, sign)}'
        os.makedirs(out, exist_ok=True)
        pi, ps, ck = per_image[(share, sign)], per_split[(share, sign)], checks[(share, sign)]
        with open(f'{out}/per_image.csv', 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['tree', 'split', 'method', 'image', *STATS]); w.writerows(pi)
        with open(f'{out}/per_split.csv', 'w', newline='') as f:
            w = csv.writer(f); w.writerow(['tree', 'split', 'method', 'n_images', *STATS]); w.writerows(ps)
        checked = [c for c in ck if c['match'] is not None]
        summary = {'definition': __doc__.split('Run with')[0].strip(), 'share': share, 'sign': sign,
                   'mask_checks_all_match': all(c['match'] for c in checked),
                   'mask_checks_n_checked': len(checked), 'mask_checks_n_without_roar_run': len(ck) - len(checked),
                   'mask_checks': ck, 'variants': {}}
        for tree in variants:
            v = summary['variants'][tree] = {}
            for k, st in enumerate(STATS):
                v[st] = {}
                for method in methods:
                    img = [r[4 + k] for r in pi if r[0] == tree and r[2] == method]
                    v[st][method] = {'over_images': iqr(img),
                                     'over_split_means': iqr(list(split_means(ps, tree, method, k).values()))}
                if 'SRFAMap' in methods:
                    base = split_means(ps, tree, 'SRFAMap', k)
                    for other in methods:
                        if other != 'SRFAMap':
                            v[st][f'wilcoxon_SRFAMap_vs_{other}'] = paired(base, split_means(ps, tree, other, k))
        json.dump(summary, open(f'{out}/summary.json', 'w'), indent=1)
        print(label(share, sign), 'mask checks all match:', summary['mask_checks_all_match'],
              f"({len(checked)} checked, {len(ck) - len(checked)} without a ROAR run)", flush=True)

    if 'postop' in signs and 'random-control' in signs:
        for share in shares:
            top, rnd = per_split[(share, 'postop')], per_split[(share, 'random-control')]
            res = {'share': share, 'meaning': 'per-split mean of the top (postop) selection minus that of the '
                                              'same map\'s random-control draw; Wilcoxon over splits', 'variants': {}}
            for tree in variants:
                res['variants'][tree] = {st: {m: paired(split_means(top, tree, m, k), split_means(rnd, tree, m, k))
                                              for m in methods} for k, st in enumerate(STATS)}
            json.dump(res, open(f'{a.out}/p{share:g}_top_vs_random.json', 'w'), indent=1)


if __name__ == '__main__':
    sys.exit(main())
