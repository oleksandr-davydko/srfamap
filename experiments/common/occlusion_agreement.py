"""SRFAMap versus occlusion on the test maps: no retraining, only cached maps are read.

Occlusion measures directly how far the base model's predicted-class logit falls when a
7x7 patch is removed, and the SRFAMap explains the same logit (--attribution-mode logit),
so per image and per patch:

    attribution = sum of the SRFAMap over the patch's 49 pixels
    drop        = the occlusion logit drop of that patch

Reading the drop back from a map: engines/occlusion.py writes each pixel as the mean drop
over the patches covering it, and with stride = patch only the last patch of an axis, flush
with the edge, overlaps its neighbour. A patch's drop is therefore read from the pixels no
other patch covers (exclusive rows x exclusive columns); those all hold the drop unchanged,
which `max_within_patch_sd` confirms. A patch with no tissue in that region has no readable
drop and is left out. Tissue = pixels where either map is nonzero (both maps are 0 outside
tissue). The attribution sums the full patch, overlap included, as that is what was removed.

Per image:
    pearson, spearman      over the image's patches
    pearson_full           pearson over the patches that are all tissue: a patch at the
                           tissue edge has few pixels, so both of its values are small and
                           that alone would raise the correlation
    pearson_mismatched     attribution of this image against the drops of the next image
                           of the split, on the patches both have: what shared spatial
                           layout alone gives
    top1_hit               the top attribution patch is the top drop patch (chance 1/T)
    top10_overlap          share of the top 10% attribution patches among the top 10% drop
                           patches (chance k/T)
    sign_agreement         share of patches where the two signs agree, among patches where
                           neither is 0 (chance from each map's share of positive patches)

Results: <out>/occlusion_agreement_images.csv (one row per image) and
<out>/occlusion_agreement_summary.csv (per dataset: the mean over each split's images, then
mean and sd over splits, with n_splits and n_images).

Usage:
    python -m experiments.common.occlusion_agreement --occlusion-root <dir> --saliency-root <dir> --out <dir>
Both roots hold results_<name>_logit/<tree>/<split>/maps/.
"""
import argparse
import csv
import glob
import json
import math
import os

import numpy as np

METRICS = ('pearson', 'spearman', 'pearson_full', 'pearson_mismatched', 'top1_hit', 'top1_chance',
           'top10_overlap', 'top10_chance', 'sign_agreement', 'sign_chance')
TOP_SHARE = 0.1


def patch_positions(size, patch, stride):
    """Top-left corners along one axis, as engines/occlusion.py makes them (it is not
    imported so that this script needs numpy only; a test keeps the two equal)."""
    starts = list(range(0, max(1, size - patch + 1), stride))
    if starts[-1] + patch < size:
        starts.append(size - patch)
    return starts


def axis_operators(size, patch, stride):
    """(patches, size) 0/1 matrices: the pixels of each patch along one axis, and those of
    them no other patch covers."""
    starts = patch_positions(size, patch, stride)
    member = np.zeros((len(starts), size))
    for i, s in enumerate(starts):
        member[i, s:s + patch] = 1
    return member, member * (member.sum(axis=0) == 1)


def patch_tables(occlusion, saliency, patch, stride):
    """(N, H, W) maps -> per image and patch: drop (NaN where unreadable), attribution,
    tissue pixel count, and the largest sd of the occlusion values inside a patch's
    exclusive region."""
    occlusion, saliency = occlusion.astype('float64'), saliency.astype('float64')
    tissue = ((occlusion != 0) | (saliency != 0)).astype('float64')
    rows, rows_only = axis_operators(occlusion.shape[1], patch, stride)
    cols, cols_only = axis_operators(occlusion.shape[2], patch, stride)

    def over(r, c, x):
        return (r @ x @ c.T).reshape(len(x), -1)

    count = over(rows_only, cols_only, tissue)
    total = over(rows_only, cols_only, occlusion * tissue)
    squares = over(rows_only, cols_only, occlusion ** 2 * tissue)
    readable = count > 0
    drop = np.full(count.shape, np.nan)
    drop[readable] = total[readable] / count[readable]
    variance = squares[readable] / count[readable] - drop[readable] ** 2
    sd = math.sqrt(max(float(variance.max()), 0.0)) if variance.size else 0.0
    return drop, over(rows, cols, saliency), over(rows, cols, tissue), sd


def correlation(x, y):
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return math.nan
    return float(np.corrcoef(x, y)[0, 1])


def ranks(x):
    """Ranks with ties averaged."""
    values, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    ends = np.cumsum(counts)
    return ((ends - (counts - 1) / 2)[inverse]).astype('float64')


def image_metrics(drop, attribution, tissue_px, patch, other_drop=None):
    """The metrics of one image; `other_drop` is the next image's drops for the control."""
    keep = ~np.isnan(drop) & (tissue_px > 0)
    d, a = drop[keep], attribution[keep]
    out = dict.fromkeys(METRICS, math.nan)
    out['n_patches'] = int(keep.sum())
    if len(d) == 0:
        return out
    k = max(1, math.ceil(TOP_SHARE * len(d)))
    top_a = set(np.argsort(-a, kind='stable')[:k].tolist())
    top_d = set(np.argsort(-d, kind='stable')[:k].tolist())
    out.update(pearson=correlation(a, d), spearman=correlation(ranks(a), ranks(d)),
               top1_hit=float(np.argmax(a) == np.argmax(d)), top1_chance=1 / len(d),
               top10_overlap=len(top_a & top_d) / k, top10_chance=k / len(d))
    full = tissue_px[keep] == patch * patch
    out['pearson_full'] = correlation(a[full], d[full])
    signed = (a != 0) & (d != 0)
    if signed.any():
        pa, pd = float((a[signed] > 0).mean()), float((d[signed] > 0).mean())
        out['sign_agreement'] = float(((a[signed] > 0) == (d[signed] > 0)).mean())
        out['sign_chance'] = pa * pd + (1 - pa) * (1 - pd)
    if other_drop is not None:
        both = keep & ~np.isnan(other_drop)
        out['pearson_mismatched'] = correlation(attribution[both], other_drop[both])
    return out


def split_rows(occlusion, saliency, patch, stride):
    """One metrics dict per image of a split, and the patch-reading check."""
    drop, attribution, tissue_px, sd = patch_tables(occlusion, saliency, patch, stride)
    n = len(drop)
    return [image_metrics(drop[i], attribution[i], tissue_px[i], patch,
                          drop[(i + 1) % n] if n > 1 else None) for i in range(n)], sd


def read_settings(occlusion_dir, saliency_dir):
    """The patch and stride, after checking both maps explain the predicted-class logit."""
    with open(f'{occlusion_dir}/test_occlusion_raw_meta.json') as f:
        occlusion = json.load(f)
    with open(f'{saliency_dir}/test_saliency_raw_meta.json') as f:
        saliency = json.load(f)
    if occlusion['target'] != 'predicted-class logit' or saliency['attribution_mode'] != 'logit':
        raise ValueError(f'{occlusion_dir}: targets differ ({occlusion["target"]}, {saliency["attribution_mode"]})')
    if occlusion['stride'] != occlusion['patch']:
        raise ValueError(f'{occlusion_dir}: stride {occlusion["stride"]} is not the patch {occlusion["patch"]}')
    return occlusion['patch'], occlusion['stride']


def summarise(rows, metrics=METRICS):
    """Per dataset: each metric's mean per split, then mean and sd over splits."""
    summary = []
    for dataset in sorted({r['dataset'] for r in rows}):
        mine = [r for r in rows if r['dataset'] == dataset]
        splits = sorted({r['split'] for r in mine})
        line = {'dataset': dataset, 'n_splits': len(splits), 'n_images': len(mine),
                'patches_per_image': float(np.mean([r['n_patches'] for r in mine]))}
        for m in metrics:
            per_split = []
            for s in splits:
                values = np.array([r[m] for r in mine if r['split'] == s], dtype='float64')
                values = values[~np.isnan(values)]
                if len(values):
                    per_split.append(values.mean())
            line[f'{m}_mean'] = float(np.mean(per_split)) if per_split else math.nan
            line[f'{m}_sd'] = float(np.std(per_split, ddof=1)) if len(per_split) > 1 else math.nan
            line[f'{m}_images'] = sum(not math.isnan(r[m]) for r in mine)
        summary.append(line)
    return summary


def write_csv(path, rows):
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--occlusion-root', required=True)
    parser.add_argument('--saliency-root', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows, largest_sd, shapes = [], 0.0, {}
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
        support = float(((occlusion != 0) != (saliency != 0)).mean())
        metrics, sd = split_rows(occlusion, saliency, patch, stride)
        largest_sd = max(largest_sd, sd)
        shapes[tree] = occlusion.shape[1:]
        rows += [{'dataset': tree, 'split': int(split), 'image': i, 'support_mismatch': support, **m}
                 for i, m in enumerate(metrics)]
        print(f'{relative}: {len(metrics)} images, support mismatch {support:.5f}, sd in patch {sd:.2e}', flush=True)
    write_csv(f'{args.out}/occlusion_agreement_images.csv', rows)
    summary = summarise(rows)
    write_csv(f'{args.out}/occlusion_agreement_summary.csv', summary)
    print(f'max_within_patch_sd {largest_sd:.3e}; largest support mismatch {max(r["support_mismatch"] for r in rows):.5f}')
    for line in summary:
        print(line['dataset'], shapes[line['dataset']], f'splits {line["n_splits"]} images {line["n_images"]}',
              f'patches {line["patches_per_image"]:.0f}',
              ' '.join(f'{m} {line[m + "_mean"]:.3f}' for m in METRICS))


if __name__ == '__main__':
    main()
