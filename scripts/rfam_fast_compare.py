"""Compare the radiomics_rs + torch RFAM backend with PyRadiomics, map by map, and time both.

For every feature of every GLSZM/GLDM/NGTDM config in the pipeline's feature list it
builds the map both ways on the sample images in tests/data and reports the largest
difference and the wall time per map. PyRadiomics goes through the exact code the
pipeline uses (SaliencyMapGenerator._build_activation_extractor + _place_feature_map).

GLCM and GLRLM are left out: the backend uses the classifier's single direction, where
PyRadiomics averages over all of them, so the maps differ by design (their per-voxel
matrices and feature values are tested in tests/test_voxel_features_vs_pyradiomics.py).

    python scripts/rfam_fast_compare.py [--dataset kermany|liver] [--images 0,1] [--methods glcm,ngtdm]
        [--features MCC,Contrast] [--device cuda] [--skip-pyradiomics]
"""
import argparse
import logging
import os
import sys
import time
import types

import numpy as np
import SimpleITK as sitk
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from radiomics_saliency import config  # noqa: E402
from radiomics_saliency.engines import voxel_features  # noqa: E402
from radiomics_saliency.engines.saliency_engine import SaliencyMapGenerator, _place_feature_map  # noqa: E402
from radiomics_saliency.feature_extraction import get_method_features_list  # noqa: E402
from radiomics_saliency.steps.features import build_extraction_parameters  # noqa: E402

logging.getLogger('radiomics').setLevel(logging.ERROR)


COMPARABLE = ('glszm', 'gldm', 'ngtdm')


def unique_configs():
    """The distinct configs of the families whose definition the backend shares with
    PyRadiomics."""
    seen, result = set(), []
    for method, params in build_extraction_parameters(config.image_max_width):
        if method not in COMPARABLE:
            continue
        key = (method, params.get('distance'), params.get('delta'), params.get('alpha'))
        if key not in seen:
            seen.add(key)
            result.append((method, params))
    return result


def pyradiomics_map(extractor_owner, image, method, name, params):
    mask = voxel_features.roi_mask(image).astype('uint8')
    extractor = SaliencyMapGenerator._build_activation_extractor(extractor_owner, method, name, params)
    result = extractor.execute(sitk.GetImageFromArray(image), sitk.GetImageFromArray(mask), voxelBased=True)
    key = f'original_{method}_{name}'
    return _place_feature_map(sitk.GetArrayFromImage(result[key]), result[key], image)


def compare(a, b):
    """Largest absolute difference, and relative to the map's own range; NaN positions
    must agree."""
    nan_mismatch = int(np.sum(np.isnan(a) != np.isnan(b)))
    both = ~np.isnan(a) & ~np.isnan(b)
    if not both.any():
        return 0.0, 0.0, nan_mismatch
    diff = np.abs(a[both].astype(np.float64) - b[both].astype(np.float64))
    scale = max(np.ptp(a[both]), np.abs(a[both]).max(), 1e-12)
    return float(diff.max()), float(diff.max() / scale), nan_mismatch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='kermany', choices=['kermany', 'liver'])
    parser.add_argument('--images', default=None)
    parser.add_argument('--methods', default=None)
    parser.add_argument('--features', default=None)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--skip-pyradiomics', action='store_true')
    parser.add_argument('--out', default=None, help='CSV path for per-map results')
    args = parser.parse_args()

    images = np.load(f'tests/data/{args.dataset}_samples.npz')['images']
    if args.images:
        images = images[[int(i) for i in args.images.split(',')]]
    methods = set(args.methods.split(',')) if args.methods else None
    features = set(args.features.split(',')) if args.features else None
    owner = types.SimpleNamespace(activation_extractors={})

    # Warm up CUDA and the kernels so the first map does not pay for initialisation.
    voxel_features.feature_map(images[0], 'glcm', 'Contrast', {'angle': 0, 'distance': 1}, config.activation_bin_width,
                               config.activation_kernel_radius, device=args.device)

    rows = []
    for method, params in unique_configs():
        if methods and method not in methods:
            continue
        for name in get_method_features_list(method).values():
            if features and name not in features:
                continue
            for index, image in enumerate(images):
                started = time.perf_counter()
                fast = voxel_features.feature_map(image, method, name, params, config.activation_bin_width,
                                                  config.activation_kernel_radius, device=args.device)
                if args.device.startswith('cuda'):
                    torch.cuda.synchronize()
                fast_seconds = time.perf_counter() - started
                if args.skip_pyradiomics:
                    reference, slow_seconds = None, float('nan')
                else:
                    started = time.perf_counter()
                    reference = pyradiomics_map(owner, image, method, name, params)
                    slow_seconds = time.perf_counter() - started
                abs_diff, rel_diff, nan_mismatch = (compare(reference, fast) if reference is not None
                                                    else (float('nan'),) * 2 + (0,))
                label = f"{method}{'' if not params.get('distance') else ' d=' + str(params['distance'])}" \
                        f"{'' if not params.get('alpha') else ' a=' + str(params['alpha'])}" \
                        f"{'' if not params.get('delta') else ' delta=' + str(params['delta'])}"
                rows.append((label, name, index, slow_seconds, fast_seconds, abs_diff, rel_diff, nan_mismatch))
                print(f'{label:<20} {name:<40} img{index} pyradiomics {slow_seconds:7.3f}s  fast {fast_seconds:7.4f}s  '
                      f'x{slow_seconds / fast_seconds:7.1f}  max|d| {abs_diff:.3g} rel {rel_diff:.3g} nan-mismatch {nan_mismatch}',
                      flush=True)

    if args.out:
        with open(args.out, 'w') as f:
            f.write('config;feature;image;pyradiomics_s;fast_s;max_abs_diff;max_rel_diff;nan_mismatch\n')
            for row in rows:
                f.write(';'.join(str(v) for v in row) + '\n')
    slow = sum(r[3] for r in rows)
    fast = sum(r[4] for r in rows)
    worst = max(rows, key=lambda r: r[6] if not np.isnan(r[6]) else -1)
    print(f'\n{len(rows)} maps: pyradiomics {slow:.1f}s, fast {fast:.2f}s, speed-up x{slow / fast:.1f}; '
          f'worst rel diff {worst[6]:.3g} ({worst[0]} {worst[1]} img{worst[2]}); '
          f'maps with NaN mismatch: {sum(1 for r in rows if r[7])}')


if __name__ == '__main__':
    main()
