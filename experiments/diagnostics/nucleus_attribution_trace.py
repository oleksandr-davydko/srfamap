"""Trace of the SRFAMap gradient flow: why does so little attribution reach the nucleus?

Follows one image through every stage, with the trained model, and measures each stage per
region (nucleus, cytoplasm, outside; a multi-level Otsu mask, approximate):

    image -> texture matrices x -> features -> standardise -> MLP -> logit
    cell attribution a = (x - b) * g, g = gradient averaged along the IG path
    cell -> pixels (radiomics_rs *_saliency_map) -> per-matrix max scaling -> sum

Stages tested:
    gradient     the path gradient g and the input-side gradient at x, per pixel via the
                 projection (linear in its attributions, so any cell array can be projected)
    lost mass    share of |a| on cells absent from the image (x = 0), which reach no pixel
    multiplicity the projection gives a cell's full a to every pair/run/zone counted in it, so
                 a cell's total on the map is a * count. 'conserved' maps divide that out
    scaling      the per-matrix division by max |map| before the sum
    replay       occlusion in matrix space: for each occlusion patch the true score drop
                 against g . (x - x_without_patch). A high correlation means the gradient
                 holds the nucleus evidence and the projection is what loses it.

Variants scored against the occlusion maps (per-patch Pearson) and per region:
    reported            sum_m M_m / max|M_m|   (must reproduce the cached maps)
    unscaled            sum_m M_m
    conserved           sum_m C_m              C_m = projection of a / multiplicity
    conserved_scaled    sum_m C_m / max|C_m|

Writes to --out: trace_images.csv, trace_matrices.csv, trace_summary.json. Nothing else.

    python -m experiments.diagnostics.nucleus_attribution_trace --out DIR --occlusion test_occlusion_raw.npy \\
        --cached-saliency test_saliency_raw.npy [--images 100] [--patch 7] \\
        -- <statistical_radiomics_saliency_maps.py arguments with --step saliency>
"""
import argparse
import json
import math
import os
import runpy
import sys

import numpy as np

from experiments.paths import CLI, REPO
from experiments.common.occlusion_agreement import correlation, image_metrics, patch_positions, patch_tables, write_csv

REGIONS = ('nucleus', 'cytoplasm', 'outside')
VARIANTS = ('reported', 'unscaled', 'conserved', 'conserved_scaled')


def region_masks(image):
    """Nucleus: largest dark component, filled. Cell: the mid-class components touching it."""
    from scipy import ndimage as ni
    from skimage.filters import threshold_multiotsu
    image = np.asarray(image, dtype='float64')
    low, high = threshold_multiotsu(image, classes=3)
    labels, n = ni.label(image < low)
    if n == 0:
        nucleus = np.zeros(image.shape, dtype=bool)
    else:
        sizes = ni.sum(image < low, labels, range(1, n + 1))
        nucleus = ni.binary_fill_holes(labels == 1 + int(np.argmax(sizes)))
    labels, _ = ni.label(image < high)
    touching = np.unique(labels[nucleus])
    cell = ni.binary_fill_holes(np.isin(labels, touching[touching > 0]))
    return {'nucleus': nucleus, 'cytoplasm': cell & ~nucleus, 'outside': ~cell}


def multiplicity(method, x):
    """How many times the projection hands out each cell's attribution, 0 for absent cells."""
    columns = np.arange(x.shape[1], dtype='float64')[None, :] + 1
    if method == 'glcm':
        return x.astype('float64')
    if method in ('glrlm', 'glszm', 'gldm'):
        return x * columns
    if method == 'ngtdm':
        n = x[:, :1].astype('float64')
        return np.concatenate([n, n, 9 * n], axis=1)
    raise ValueError(method)


def conserved(method, attribution, x):
    """Attribution per handed-out share: projecting this keeps a cell's total at about a."""
    divisor = multiplicity(method, x)
    return np.divide(attribution, divisor, out=np.zeros(attribution.shape, dtype='float64'),
                     where=divisor > 0).astype('float32')


def shares(values, masks):
    """Share of sum |values| per region."""
    magnitude = np.abs(values)
    total = magnitude.sum()
    return {r: float(magnitude[masks[r]].sum() / total) if total > 0 else math.nan for r in REGIONS}


def means_by_region(values, masks):
    return {r: float(np.asarray(values)[masks[r]].mean()) if masks[r].any() else math.nan for r in REGIONS}


def main():
    argv = sys.argv[1:]
    if '--' not in argv:
        raise SystemExit('usage: nucleus_attribution_trace.py --out DIR --occlusion F --cached-saliency F [...] -- <CLI arguments>')
    cut = argv.index('--')
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--occlusion', required=True)
    parser.add_argument('--cached-saliency', required=True)
    parser.add_argument('--images', type=int, default=100)
    parser.add_argument('--patch', type=int, default=7)
    parser.add_argument('--grad-batch', type=int, default=4)
    args = parser.parse_args(argv[:cut])
    os.makedirs(args.out, exist_ok=True)

    os.chdir(REPO)
    import torch
    from captum.attr._utils.approximation_methods import approximation_parameters
    from radiomics_saliency.feature_extraction import (get_mapping_method, get_texture_matrices,
                                                       prepare_radiomics_rs_attributions, prepare_radiomics_rs_image)
    from radiomics_saliency.steps import saliency as saliency_step

    def study(images, predicted_labels, generator, cache_path, description='', **kwargs):
        if not os.path.basename(cache_path).startswith('test_'):
            return None
        n = min(args.images, len(images))
        labels = np.asarray(predicted_labels).reshape(-1)
        n_steps = int(kwargs.get('saliency_n_steps', 32))
        occlusion = np.load(args.occlusion)
        cached = np.load(args.cached_saliency)
        generator.model.eval()
        target = generator.margin_target
        vectorizer = generator.vectorizer
        configs = generator.feature_configs
        baseline = generator.baseline_pool[:1]
        step_sizes, alphas = approximation_parameters('gausslegendre')
        weights = torch.tensor(step_sizes(n_steps), dtype=torch.float, device=generator.device)
        nodes = torch.tensor(alphas(n_steps), dtype=torch.float, device=generator.device)

        def score(points, c):
            target.set_targets(torch.full((1,), int(c), dtype=torch.long, device=generator.device), None)
            return target(points).reshape(-1)

        def gradient(points, c):
            points = points.clone().requires_grad_(True)
            return torch.autograd.grad(score(points, c).sum(), points)[0]

        def split(vector):
            return [m[0].detach().cpu().numpy() for m in vectorizer.inverse_transform(vector.reshape(1, -1))]

        image_rows, matrix_rows, examples = [], [], []
        for i in range(n):
            image, c = images[i], int(labels[i])
            prepared = prepare_radiomics_rs_image(image)
            masks = region_masks(image)
            x_list = get_texture_matrices(image, configs)
            x = vectorizer.transform(x_list).to(torch.float).to(generator.device)
            path = torch.zeros_like(x)
            for start in range(0, n_steps, args.grad_batch):
                a_k = nodes[start:start + args.grad_batch, None]
                points = baseline + a_k * (x - baseline)
                path += (weights[start:start + args.grad_batch, None] * gradient(points, c)).sum(0, keepdim=True)
            local = gradient(x, c)
            attribution = (x - baseline) * path
            with torch.no_grad():
                f_x, f_b = float(score(x, c)[0]), float(score(baseline, c)[0])
            a_list, g_list, b_list = split(attribution), split(path), split(baseline)

            def project(cfg, values):
                method, parameters = cfg
                return get_mapping_method(method, **parameters)(
                    image=prepared, attributions=prepare_radiomics_rs_attributions(values)).astype('float64')

            sums = dict.fromkeys(VARIANTS, 0.0)
            for cfg, x_m, a_m, g_m, b_m in zip(configs, x_list, a_list, g_list, b_list):
                method = cfg[0]
                m_raw = project(cfg, a_m)
                c_raw = project(cfg, conserved(method, a_m, x_m))
                sums['reported'] = sums['reported'] + m_raw / (np.abs(m_raw).max() + sys.float_info.epsilon)
                sums['unscaled'] = sums['unscaled'] + m_raw
                sums['conserved'] = sums['conserved'] + c_raw
                sums['conserved_scaled'] = sums['conserved_scaled'] + c_raw / (np.abs(c_raw).max() + sys.float_info.epsilon)
                present = x_m > 0
                abs_a = np.abs(a_m).astype('float64')
                # Per pixel: the mean over a pixel's memberships of each factor of a = (x - b) g.
                memberships = project(cfg, np.ones_like(a_m))
                safe = np.where(memberships > 0, memberships, 1)
                row = {'image': i, 'matrix': method, 'sum_a': float(a_m.sum()), 'sum_abs_a': float(abs_a.sum()),
                       'abs_a_absent_share': float(abs_a[~present].sum() / max(abs_a.sum(), 1e-30)),
                       'max_abs_map': float(np.abs(m_raw).max()), 'conservation': float(c_raw.sum() / (2 * a_m.sum()))
                       if method == 'glcm' and a_m.sum() else math.nan}
                for name, values in (('abs_a', np.abs(a_m)), ('abs_g', np.abs(g_m)), ('abs_dx', np.abs(x_m - b_m)),
                                     ('count', x_m)):
                    per_pixel = project(cfg, values) / safe
                    for region, value in means_by_region(per_pixel, masks).items():
                        row[f'{name}_{region}'] = value
                for region, value in means_by_region(memberships, masks).items():
                    row[f'memberships_{region}'] = value
                for region, value in shares(m_raw, masks).items():
                    row[f'map_share_{region}'] = value
                for region, value in shares(c_raw, masks).items():
                    row[f'conserved_share_{region}'] = value
                # Cancellation: |sum a| against sum |a| of the terms a pixel receives.
                absolute = project(cfg, np.abs(a_m))
                for region in REGIONS:
                    m = masks[region]
                    row[f'cancel_{region}'] = float(np.abs(m_raw[m]).sum() / max(absolute[m].sum(), 1e-30))
                matrix_rows.append(row)

            # Occlusion replayed in matrix space.
            size = image.shape[0]
            starts = patch_positions(size, args.patch, args.patch)
            boxes = [(y, x0) for y in starts for x0 in starts]
            removed = []
            for y, x0 in boxes:
                mask = np.zeros(image.shape, dtype=np.uint8)
                mask[y:y + args.patch, x0:x0 + args.patch] = 1
                removed.append(vectorizer.transform(get_texture_matrices(image, configs, mask=mask)))
            removed = torch.cat(removed).to(torch.float).to(generator.device)
            with torch.no_grad():
                true_drop = np.concatenate([(f_x - score(removed[s:s + 32], c)).cpu().numpy()
                                            for s in range(0, len(removed), 32)])
                delta = x - removed
                by_path = (delta * path).sum(1).cpu().numpy()
                by_local = (delta * local).sum(1).cpu().numpy()
            patch_region = []
            for y, x0 in boxes:
                votes = [masks[r][y:y + args.patch, x0:x0 + args.patch].mean() for r in REGIONS]
                patch_region.append(REGIONS[int(np.argmax(votes))])
            patch_region = np.array(patch_region)

            row = {'image': i, 'predicted': c, 'f_x': f_x, 'f_b': f_b,
                   'completeness_gap': float(attribution.sum().item() - (f_x - f_b)),
                   'reproduction_r': correlation(sums['reported'].ravel(), cached[i].ravel().astype('float64')),
                   'replay_r_path': correlation(true_drop, by_path), 'replay_r_local': correlation(true_drop, by_local),
                   'nucleus_area': float(masks['nucleus'].mean()), 'cytoplasm_area': float(masks['cytoplasm'].mean())}
            for region in REGIONS:
                pick = patch_region == region
                row[f'true_abs_drop_{region}'] = float(np.abs(true_drop[pick]).mean()) if pick.any() else math.nan
                row[f'path_abs_drop_{region}'] = float(np.abs(by_path[pick]).mean()) if pick.any() else math.nan
            occ = occlusion[i:i + 1]
            for name in VARIANTS:
                drop, attr, tissue, _ = patch_tables(occ, sums[name][None].astype('float32'), args.patch, args.patch)
                row[f'{name}_pearson'] = image_metrics(drop[0], attr[0], tissue[0], args.patch)['pearson']
                for region, value in shares(sums[name], masks).items():
                    row[f'{name}_share_{region}'] = value
            for region, value in shares(occlusion[i].astype('float64'), masks).items():
                row[f'occlusion_share_{region}'] = value
            image_rows.append(row)
            print(f'[{i + 1}/{n}] replay r {row["replay_r_path"]:.3f} reported r {row["reported_pearson"]:.3f} '
                  f'conserved r {row["conserved_pearson"]:.3f}', flush=True)

        write_csv(f'{args.out}/trace_images.csv', image_rows)
        write_csv(f'{args.out}/trace_matrices.csv', matrix_rows)

        def mean_sd(rows, key):
            values = np.array([r[key] for r in rows], dtype='float64')
            values = values[~np.isnan(values)]
            return {'mean': float(values.mean()), 'sd': float(values.std(ddof=1)), 'n': int(len(values))} if len(values) > 1 else None

        summary = {'images': {k: mean_sd(image_rows, k) for k in image_rows[0] if k != 'image'}, 'matrices': {}}
        for method in sorted({r['matrix'] for r in matrix_rows}):
            rows = [r for r in matrix_rows if r['matrix'] == method]
            summary['matrices'][method] = {k: mean_sd(rows, k) for k in rows[0] if k not in ('image', 'matrix')}
        with open(f'{args.out}/trace_summary.json', 'w') as f:
            json.dump(summary, f, indent=1)
        print('done', flush=True)
        os._exit(0)

    saliency_step.generate_and_cache_saliency_maps = study
    sys.argv = ['statistical_radiomics_saliency_maps.py'] + argv[cut + 1:]
    runpy.run_path(CLI, run_name='__main__')
    raise SystemExit('the CLI ended before reaching the test maps: was --step saliency given?')


if __name__ == '__main__':
    main()
