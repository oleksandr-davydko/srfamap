"""Influence of the Integrated-Gradients reference on SRFAMap (review weakness 4, 2026-10-27).

SRFAMap attributes along a straight path from ONE reference texture-matrix vector, the
first image of the split's baseline pool (64 training images drawn with seed 0; eg_samples
= 1). This study recomputes the test-set maps of one split with each of several pool
references (default the first 8) and measures how much the map depends on that choice:

  * top-10% overlap: the pixels KAR keeps at p10 (top 10% of the positive pixels,
    selection._saliency_selection_mask(map, 90, 'postop')) under reference a and b,
    |A & B| / min(|A|, |B|), next to the overlap two random draws of those sizes from the
    tissue would have (max(|A|, |B|) / tissue);
  * Spearman rank correlation of the two maps over the attributed (non-zero) pixels;
  * sign agreement over the attributed pixels.

Each statistic is computed per test image and per reference pair, summarised by its median
over images. Nothing in the model directory is written: the CLI runs with --step saliency
as usual, but the train/dev maps are skipped and the test maps are made here, once per
reference, and saved to --out together with the statistics; then the process exits.

    python -m experiments.diagnostics.ig_reference_study --out DIR [--references 0,1,...,7] [--max-images N] \\
        -- <statistical_radiomics_saliency_maps.py arguments with --step saliency>

experiments/diagnostics/run_ig_reference_study.py builds those arguments from the pipeline config.
"""
import argparse
import itertools
import json
import os
import runpy
import sys

import numpy as np

from experiments.paths import CLI, REPO


def top_overlap(map_a, map_b, percentile=90):
    """(overlap, chance) of the KAR top selections of two maps of one image; NaN if either
    selection is empty. chance = the overlap two uniform draws of the same sizes from the
    tissue (pixels attributed by either map) would have in expectation."""
    from radiomics_saliency.engines.selection import _saliency_selection_mask
    a = _saliency_selection_mask(map_a, percentile, 'postop')
    b = _saliency_selection_mask(map_b, percentile, 'postop')
    na, nb = int(a.sum()), int(b.sum())
    tissue = int(((map_a != 0) | (map_b != 0)).sum())
    if min(na, nb) == 0 or tissue == 0:
        return float('nan'), float('nan')
    return float((a & b).sum()) / min(na, nb), max(na, nb) / tissue


def rank_agreement(map_a, map_b):
    """(Spearman rho, sign agreement) over the pixels either map attributes."""
    from scipy.stats import spearmanr
    keep = (map_a != 0) | (map_b != 0)
    x, y = map_a[keep], map_b[keep]
    if x.size < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return float('nan'), float('nan')
    return float(spearmanr(x, y).correlation), float(np.mean(np.sign(x) == np.sign(y)))


def summarise(maps, references, percentile=90):
    """Per reference pair: medians over images of overlap, chance overlap, Spearman and sign
    agreement. ``maps`` maps reference index -> (N, H, W) array."""
    pairs = []
    for a, b in itertools.combinations(references, 2):
        rows = []
        for i in range(len(maps[a])):
            ov, ch = top_overlap(maps[a][i], maps[b][i], percentile)
            rho, sign = rank_agreement(maps[a][i], maps[b][i])
            rows.append((ov, ch, rho, sign))
        rows = np.array(rows, dtype=float)
        med = np.nanmedian(rows, axis=0)
        pairs.append({'a': int(a), 'b': int(b), 'top_overlap': med[0], 'top_overlap_chance': med[1],
                      'spearman': med[2], 'sign_agreement': med[3],
                      'top_overlap_p10': float(np.nanpercentile(rows[:, 0], 10)),
                      'spearman_p10': float(np.nanpercentile(rows[:, 2], 10))})
    keys = ('top_overlap', 'top_overlap_chance', 'spearman', 'sign_agreement')
    return {'pairs': pairs,
            'all_pairs_median': {k: float(np.median([p[k] for p in pairs])) for k in keys},
            'all_pairs_min': {k: float(np.min([p[k] for p in pairs])) for k in keys},
            'vs_reference_0': [p for p in pairs if p['a'] == references[0]]}


def main():
    argv = sys.argv[1:]
    if '--' not in argv:
        raise SystemExit('usage: ig_reference_study.py --out DIR [...] -- <CLI arguments>')
    cut = argv.index('--')
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--references', default='0,1,2,3,4,5,6,7')
    parser.add_argument('--max-images', type=int, default=0, help='first N test images only (0 = all)')
    args = parser.parse_args(argv[:cut])
    references = [int(r) for r in args.references.split(',')]
    os.makedirs(args.out, exist_ok=True)

    os.chdir(REPO)
    import torch
    from radiomics_saliency.steps import saliency as saliency_step

    def study(images, predicted_labels, generator, cache_path, description='', **kwargs):
        if not os.path.basename(cache_path).startswith('test_'):
            return None                                   # train/dev maps are not needed
        if args.max_images:
            images, predicted_labels = images[:args.max_images], predicted_labels[:args.max_images]
        pool = generator.baseline_pool
        if pool is None or max(references) >= pool.shape[0]:
            raise RuntimeError(f'need a baseline pool of more than {max(references)} images')
        n_steps = int(kwargs.get('saliency_n_steps', 32))
        batch = max(1, int(kwargs.get('saliency_batch_size', 4)))
        maps = {}
        for k in references:
            generator._sample_baseline_indices = (
                lambda n, k=k: torch.arange(k, k + n, device=generator.baseline_pool.device))
            print(f'[reference {k}] {len(images)} test maps, {n_steps} steps', flush=True)
            maps[k] = generator.generate_saliency_maps(images, predicted_labels, n_steps=n_steps,
                                                       batch_size=batch)
        np.savez_compressed(f'{args.out}/test_maps_by_reference.npz',
                            references=np.array(references), predicted=np.asarray(predicted_labels),
                            **{f'ref{k}': maps[k].astype(np.float16) for k in references})
        result = {'references': references, 'n_images': int(len(images)), 'n_steps': n_steps,
                  'attribution_mode': generator.attribution_mode, 'eg_samples': int(generator.eg_samples),
                  'percentile': 90, **summarise(maps, references)}
        with open(f'{args.out}/reference_study.json', 'w') as f:
            json.dump(result, f, indent=1)
        s = result['all_pairs_median']
        print(f'[study] median over {len(result["pairs"])} reference pairs: top-10% overlap {s["top_overlap"]:.3f} '
              f'(chance {s["top_overlap_chance"]:.3f}), Spearman {s["spearman"]:.3f}, '
              f'sign agreement {s["sign_agreement"]:.3f}', flush=True)
        os._exit(0)

    saliency_step.generate_and_cache_saliency_maps = study
    sys.argv = ['statistical_radiomics_saliency_maps.py'] + argv[cut + 1:]
    runpy.run_path(CLI, run_name='__main__')
    raise SystemExit('the CLI ended before reaching the test maps: was --step saliency given?')


if __name__ == '__main__':
    main()
