"""Model randomization test, scoring: trained SRFAMaps against random-weight SRFAMaps.

Per test image, over the tissue pixels (where either map is nonzero):
    pearson, spearman          signed maps
    abs_spearman               magnitudes only, as a sign flip alone should not count as a change
    top10_overlap              share of the top 10% pixels of the trained map among those of
                               the random map (chance 0.10)
    sign_agreement             share of pixels with the same sign (sign_chance from each map's
                               share of positive pixels)
    pearson_mismatched         the trained map against the next image's trained map, on the
                               pixels tissue in both: how alike two unrelated maps are

Near 0 (and near chance) = the map depends on the learned weights. Results:
<out>/model_randomization_images.csv and _summary.csv (per dataset: the mean over each
split's images, then mean and sd over splits).

Usage:
    python -m experiments.exp4_model_randomisation.model_randomization_compare --trained-root <dir> --random-root <dir> --out <dir> [--seed 0 | --seed '*']
--trained-root holds <tree>/<split>/maps/test_saliency_raw.npy (or results_<name>/<tree>/<split>/...),
--random-root <tree>/<split>/test_saliency_random_seed<seed>.npy, as written by
statistical_radiomics_saliency_maps.py --step randomization --randomization-dir <random-root>.
"""
import argparse
import glob
import json
import math
import os

import numpy as np

from experiments.common.occlusion_agreement import correlation, ranks, summarise, write_csv

METRICS = ('pearson', 'spearman', 'abs_spearman', 'top10_overlap', 'sign_agreement', 'sign_chance',
           'pearson_mismatched')
TOP_SHARE = 0.1


def image_metrics(trained, random_map, other_trained=None):
    trained, random_map = trained.astype('float64'), random_map.astype('float64')
    tissue = (trained != 0) | (random_map != 0)
    t, r = trained[tissue], random_map[tissue]
    out = dict.fromkeys(METRICS, math.nan)
    out['n_patches'] = int(tissue.sum())         # pixels here; the name summarise() expects
    if len(t) == 0:
        return out
    k = max(1, math.ceil(TOP_SHARE * len(t)))
    top_t = set(np.argsort(-t, kind='stable')[:k].tolist())
    top_r = set(np.argsort(-r, kind='stable')[:k].tolist())
    out.update(pearson=correlation(t, r), spearman=correlation(ranks(t), ranks(r)),
               abs_spearman=correlation(ranks(np.abs(t)), ranks(np.abs(r))),
               top10_overlap=len(top_t & top_r) / k)
    signed = (t != 0) & (r != 0)
    if signed.any():
        pt, pr = float((t[signed] > 0).mean()), float((r[signed] > 0).mean())
        out['sign_agreement'] = float(((t[signed] > 0) == (r[signed] > 0)).mean())
        out['sign_chance'] = pt * pr + (1 - pt) * (1 - pr)
    if other_trained is not None:
        both = tissue & (other_trained != 0)
        out['pearson_mismatched'] = correlation(trained[both], other_trained[both].astype('float64'))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--trained-root', required=True)
    parser.add_argument('--random-root', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--seed', default='0', help='seed of the random maps; * takes each model its own')
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows, runs = [], []
    found = sorted(glob.glob(f'{args.random_root}/*/*/test_saliency_random_seed{args.seed}.npy'))
    if not found:
        raise SystemExit(f'no random maps of seed {args.seed} under {args.random_root}')
    for path in found:
        split_dir = os.path.dirname(path).replace('\\', '/')
        tree, split = split_dir.split('/')[-2:]
        matches = (glob.glob(f'{args.trained_root}/{tree}/{split}/maps/test_saliency_raw.npy')
                   + glob.glob(f'{args.trained_root}/results_*/{tree}/{split}/maps/test_saliency_raw.npy'))
        if len(matches) != 1:
            raise ValueError(f'{tree}/{split}: {len(matches)} trained maps under {args.trained_root}')
        trained, random_maps = np.load(matches[0]), np.load(path)
        if trained.shape != random_maps.shape:
            raise ValueError(f'{tree}/{split}: shapes differ, {trained.shape} and {random_maps.shape}')
        with open(os.path.splitext(path)[0] + '_meta.json') as f:
            meta = json.load(f)
        runs.append({'dataset': tree, 'split': int(split), **{k: meta[k] for k in (
            'reproduction_r', 'random_test_mcc', 'agreement_with_trained_predictions')}})
        n = len(trained)
        rows += [{'dataset': tree, 'split': int(split), 'image': i,
                  **image_metrics(trained[i], random_maps[i], trained[(i + 1) % n] if n > 1 else None)}
                 for i in range(n)]
        print(f'{tree}/{split}: {n} images', flush=True)
    write_csv(f'{args.out}/model_randomization_images.csv', rows)
    write_csv(f'{args.out}/model_randomization_runs.csv', runs)
    summary = summarise(rows, METRICS)
    write_csv(f'{args.out}/model_randomization_summary.csv', summary)
    print(f'lowest reproduction r {min(r["reproduction_r"] for r in runs):.6f}')
    for line in summary:
        print(line['dataset'], f'splits {line["n_splits"]} images {line["n_images"]}',
              ' '.join(f'{m} {line[m + "_mean"]:.3f}±{line[m + "_sd"]:.3f}' for m in METRICS))


if __name__ == '__main__':
    main()
