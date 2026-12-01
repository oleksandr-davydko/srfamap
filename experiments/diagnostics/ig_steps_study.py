"""Does the number of Integrated-Gradients steps change the SRFAMap? (completeness follow-up, 2026-10-31)

The reported maps use 32 IG steps, at which the completeness error is large on some images
(TB masked split 9: median relative error 0.29 at 32 steps, 0.013 at 128). This study
recomputes the test-set maps of one split at several step counts (default 32 and 128), with
the same model, target and reference as the reported maps, and measures per test image how
much the map changes between the lowest and every other step count:

  * Pearson and Spearman correlation and sign agreement over the pixels either map attributes;
  * top-q% overlap (q = 1, 5, 10) of the KAR selections (top q% of each map's positive pixels,
    selection._saliency_selection_mask(map, 100 - q, 'postop')): |A & B| / min(|A|, |B|), the
    Jaccard index, and the overlap uniform draws from each map's own positives would give;
  * the relative change ||m_k - m_low|| / ||m_k||;
  * the completeness relative error of the image at each step count, so the change can be
    related to it.

Nothing in the model directory is written: the CLI runs with --step saliency as usual, but the
train/dev maps are skipped and the test maps are made here, then the process exits.

    python -m experiments.diagnostics.ig_steps_study --out DIR [--steps 32,128] [--max-images N] \\
        -- <statistical_radiomics_saliency_maps.py arguments with --step saliency>

experiments/diagnostics/run_ig_reference_study.py --study steps builds those arguments from the pipeline config.
"""
import argparse
import json
import os
import runpy
import sys

import numpy as np

from experiments.paths import CLI, REPO
SHARES = (1, 5, 10)


def top_agreement(map_a, map_b, q):
    """(overlap, jaccard, chance) of the KAR top-q% selections of two maps of one image; NaN if
    either selection is empty. chance = the overlap of uniform draws of the same sizes from each
    map's own positive pixels, normalised like the overlap."""
    from radiomics_saliency.engines.selection import _saliency_selection_mask
    a = _saliency_selection_mask(map_a, 100 - q, 'postop')
    b = _saliency_selection_mask(map_b, 100 - q, 'postop')
    na, nb = int(a.sum()), int(b.sum())
    if min(na, nb) == 0:
        return (float('nan'),) * 3
    inter = int((a & b).sum())
    pa, pb = map_a > 0, map_b > 0
    chance = na * nb * int((pa & pb).sum()) / (int(pa.sum()) * int(pb.sum()) * min(na, nb))
    return inter / min(na, nb), inter / (na + nb - inter), chance


def map_agreement(map_a, map_b):
    """(Pearson, Spearman, sign agreement, relative change ||b - a|| / ||b||) over the pixels
    either map attributes."""
    from scipy.stats import pearsonr, spearmanr
    keep = (map_a != 0) | (map_b != 0)
    x, y = map_a[keep].astype(float), map_b[keep].astype(float)
    if x.size < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return (float('nan'),) * 4
    norm = np.linalg.norm(y)
    return (float(pearsonr(x, y)[0]), float(spearmanr(x, y).correlation),
            float(np.mean(np.sign(x) == np.sign(y))),
            float(np.linalg.norm(y - x) / norm) if norm else float('nan'))


def compare(maps, low, high):
    """Per-image records for the step counts ``low`` vs ``high``."""
    rows = []
    for i in range(len(maps[low])):
        pear, spear, sign, change = map_agreement(maps[low][i], maps[high][i])
        row = {'pearson': pear, 'spearman': spear, 'sign_agreement': sign, 'relative_change': change}
        for q in SHARES:
            ov, jac, ch = top_agreement(maps[low][i], maps[high][i], q)
            row.update({f'top{q}_overlap': ov, f'top{q}_jaccard': jac, f'top{q}_chance': ch})
        rows.append(row)
    return rows


def medians(rows):
    keys = rows[0].keys() if rows else []
    return {k: float(np.nanmedian([r[k] for r in rows])) for k in keys}


def main():
    argv = sys.argv[1:]
    if '--' not in argv:
        raise SystemExit('usage: ig_steps_study.py --out DIR [...] -- <CLI arguments>')
    cut = argv.index('--')
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--steps', default='32,128')
    parser.add_argument('--max-images', type=int, default=0, help='first N test images only (0 = all)')
    args = parser.parse_args(argv[:cut])
    steps = sorted(int(s) for s in args.steps.split(','))
    os.makedirs(args.out, exist_ok=True)

    os.chdir(REPO)
    from radiomics_saliency.steps import saliency as saliency_step

    def study(images, predicted_labels, generator, cache_path, description='', **kwargs):
        if not os.path.basename(cache_path).startswith('test_'):
            return None                                   # train/dev maps are not needed
        if args.max_images:
            images, predicted_labels = images[:args.max_images], predicted_labels[:args.max_images]
        batch = max(1, int(kwargs.get('saliency_batch_size', 4)))
        maps, completeness = {}, {}
        for n in steps:
            print(f'[{n} steps] {len(images)} test maps', flush=True)
            maps[n] = generator.generate_saliency_maps(images, predicted_labels, n_steps=n, batch_size=batch)
            completeness[n] = [float(r['relative_error'])
                               for r in generator.compute_completeness(images, predicted_labels, n_steps=n)]
        np.savez_compressed(f'{args.out}/test_maps_by_steps.npz', steps=np.array(steps),
                            predicted=np.asarray(predicted_labels),
                            **{f'steps{n}': maps[n].astype(np.float16) for n in steps})
        low = steps[0]
        result = {'steps': steps, 'n_images': int(len(images)), 'attribution_mode': generator.attribution_mode,
                  'eg_samples': int(generator.eg_samples),
                  'completeness_relative_error': {str(n): completeness[n] for n in steps},
                  'completeness_median': {str(n): float(np.nanmedian(completeness[n])) for n in steps},
                  'comparisons': {}}
        for n in steps[1:]:
            rows = compare(maps, low, n)
            result['comparisons'][f'{low}_vs_{n}'] = {'per_image': rows, 'median': medians(rows)}
            m = result['comparisons'][f'{low}_vs_{n}']['median']
            print(f'[study] {low} vs {n} steps, median over images: Pearson {m["pearson"]:.3f}, '
                  f'Spearman {m["spearman"]:.3f}, top-10% overlap {m["top10_overlap"]:.3f} '
                  f'(chance {m["top10_chance"]:.3f}), relative change {m["relative_change"]:.3f}', flush=True)
        with open(f'{args.out}/steps_study.json', 'w') as f:
            json.dump(result, f, indent=1)
        os._exit(0)

    saliency_step.generate_and_cache_saliency_maps = study
    sys.argv = ['statistical_radiomics_saliency_maps.py'] + argv[cut + 1:]
    runpy.run_path(CLI, run_name='__main__')
    raise SystemExit('the CLI ended before reaching the test maps: was --step saliency given?')


if __name__ == '__main__':
    main()
