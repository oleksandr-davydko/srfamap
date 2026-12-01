"""SRFAMap versus occlusion on the test maps, pixel by pixel: no patch sums, no retraining.

The companion of occlusion_agreement.py, which sums the SRFAMap over each occlusion patch.
Here the two cached maps are correlated as they are, per image, over the tissue pixels
(pixels where either map is nonzero; both are 0 outside tissue). An occlusion map is
constant inside a patch, so it cannot follow the SRFAMap's variation within a patch, which
limits how high these correlations can get.

Per image: pearson, spearman, pearson_mismatched (this image's SRFAMap against the next
image's occlusion map of the split, on the pixels that are tissue in both: what shared
spatial layout alone gives), sign_agreement among pixels where neither map is 0, and
sign_chance from each map's share of positive pixels.

--patch-sums first replaces the SRFAMap by its patch sums: every tissue pixel takes the sum of
the SRFAMap over its 7x7 occlusion patch, and where the flush edge patches overlap a pixel takes
the mean over the patches covering it, the rule of the occlusion map itself. Both maps are then
constant inside a patch and each patch counts by its tissue pixels.

Results: <out>/occlusion_pixel[_patchsum]_images.csv and _summary.csv (per dataset: the mean
over each split's images, then mean and sd over splits).

Usage:
    python -m experiments.diagnostics.occlusion_pixel_correlation --occlusion-root <dir> --saliency-root <dir> --out <dir>
                                                                  [--patch-sums]
"""
import argparse
import glob
import math
import os
import sys

import numpy as np

from experiments.common.occlusion_agreement import axis_operators, correlation, ranks, read_settings, summarise, write_csv

METRICS = ('pearson', 'spearman', 'pearson_mismatched', 'sign_agreement', 'sign_chance')


def patch_sum_maps(occlusion, saliency, patch, stride):
    """(N, H, W) SRFAMaps -> the same shape, each tissue pixel holding its patch's sum."""
    saliency = saliency.astype('float64')
    tissue = (occlusion != 0) | (saliency != 0)
    rows, _ = axis_operators(saliency.shape[1], patch, stride)
    cols, _ = axis_operators(saliency.shape[2], patch, stride)
    sums = rows @ saliency @ cols.T
    has_tissue = (rows @ tissue.astype('float64') @ cols.T) > 0
    total = rows.T @ (sums * has_tissue) @ cols
    count = rows.T @ has_tissue.astype('float64') @ cols
    result = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    result[~tissue] = 0.0
    return result


def image_metrics(occlusion, saliency, other_occlusion=None):
    """The metrics of one image's two (H, W) maps; `other_occlusion` is for the control."""
    occlusion, saliency = occlusion.astype('float64'), saliency.astype('float64')
    tissue = (occlusion != 0) | (saliency != 0)
    o, s = occlusion[tissue], saliency[tissue]
    out = dict.fromkeys(METRICS, math.nan)
    out['n_patches'] = int(tissue.sum())         # pixels here; the name summarise() expects
    if len(o) == 0:
        return out
    out.update(pearson=correlation(s, o), spearman=correlation(ranks(s), ranks(o)))
    signed = (o != 0) & (s != 0)
    if signed.any():
        po, ps = float((o[signed] > 0).mean()), float((s[signed] > 0).mean())
        out['sign_agreement'] = float(((o[signed] > 0) == (s[signed] > 0)).mean())
        out['sign_chance'] = po * ps + (1 - po) * (1 - ps)
    if other_occlusion is not None:
        both = tissue & (other_occlusion != 0)
        out['pearson_mismatched'] = correlation(saliency[both], other_occlusion[both].astype('float64'))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--occlusion-root', required=True)
    parser.add_argument('--saliency-root', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--patch-sums', action='store_true')
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows = []
    found = sorted(glob.glob(f'{args.occlusion_root}/results_*_logit/*/*/maps/test_occlusion_raw.npy'))
    if not found:
        raise SystemExit(f'no test occlusion maps under {args.occlusion_root}')
    for path in found:
        occlusion_dir = os.path.dirname(path).replace('\\', '/')
        relative = os.path.relpath(occlusion_dir, args.occlusion_root).replace('\\', '/')
        saliency_dir = f'{args.saliency_root}/{relative}'
        tree, split = relative.split('/')[1:3]
        patch, stride = read_settings(occlusion_dir, saliency_dir)
        occlusion = np.load(path)
        saliency = np.load(f'{saliency_dir}/test_saliency_raw.npy')
        if occlusion.shape != saliency.shape:
            raise ValueError(f'{relative}: shapes differ, {occlusion.shape} and {saliency.shape}')
        if args.patch_sums:
            saliency = patch_sum_maps(occlusion, saliency, patch, stride)
        n = len(occlusion)
        rows += [{'dataset': tree, 'split': int(split), 'image': i,
                  **image_metrics(occlusion[i], saliency[i], occlusion[(i + 1) % n] if n > 1 else None)}
                 for i in range(n)]
        print(f'{relative}: {n} images', flush=True)
    name = 'occlusion_pixel_patchsum' if args.patch_sums else 'occlusion_pixel'
    write_csv(f'{args.out}/{name}_images.csv', rows)
    summary = summarise(rows, METRICS)
    write_csv(f'{args.out}/{name}_summary.csv', summary)
    for line in summary:
        print(line['dataset'], f'splits {line["n_splits"]} images {line["n_images"]}',
              f'tissue pixels {line["patches_per_image"]:.0f}',
              ' '.join(f'{m} {line[m + "_mean"]:.3f}±{line[m + "_sd"]:.3f}' for m in METRICS))


if __name__ == '__main__':
    main()
