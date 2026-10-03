"""Wall-time of one RFAM map, PyRadiomics vs the radiomics_rs + torch backend.

Times ``feature_map`` (fast) and the pipeline's PyRadiomics extractor on the sample
images for a fixed set of features -- one per family/config plus the expensive GLCM ones
-- and prints per-feature times and the speed-up. Run alone: both paths use the CPU and
the fast one all of its cores.

GLCM and GLRLM are not like for like: the backend computes the config's one direction,
PyRadiomics averages over all of them (4 * distance GLCM offsets, 4 run directions), so
their speed-up includes doing 4-12x less work, and their "rel diff" is a definition
difference, not an error.

    python scripts/rfam_fast_benchmark.py [--dataset liver] [--device cuda|cpu] [--repeats 3]
"""
import argparse
import os
import sys
import time
import types

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from radiomics_saliency import config  # noqa: E402
from radiomics_saliency.engines import voxel_features  # noqa: E402
from scripts.rfam_fast_compare import compare, pyradiomics_map  # noqa: E402

CASES = [
    ('glcm', 'Contrast', {'angle': 0, 'distance': 1}),
    ('glcm', 'Correlation', {'angle': 0, 'distance': 3}),
    ('glcm', 'Imc1', {'angle': 0, 'distance': 2}),
    ('glcm', 'MCC', {'angle': 0, 'distance': 1}),
    ('glcm', 'MCC', {'angle': 0, 'distance': 3}),
    ('glrlm', 'RunEntropy', {}),
    ('glszm', 'ZoneEntropy', {}),
    ('gldm', 'DependenceEntropy', {'alpha': 1, 'delta': 3}),
    ('ngtdm', 'Busyness', {'delta': 1}),
    ('ngtdm', 'Complexity', {'delta': 3}),
]


def timed(fn, repeats, device):
    best = float('inf')
    for _ in range(repeats):
        started = time.perf_counter()
        value = fn()
        if str(device).startswith('cuda'):
            torch.cuda.synchronize()
        best = min(best, time.perf_counter() - started)
    return best, value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', default='liver', choices=['kermany', 'liver'])
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--skip-pyradiomics', action='store_true')
    parser.add_argument('--bin-width', type=float, default=None,
                        help='override config.activation_bin_width (both backends)')
    args = parser.parse_args()
    if args.bin_width is not None:
        config.activation_bin_width = args.bin_width

    images = np.load(f'tests/data/{args.dataset}_samples.npz')['images']
    owner = types.SimpleNamespace(activation_extractors={})
    voxel_features.feature_map(images[0], 'glcm', 'Contrast', {'angle': 0, 'distance': 1}, config.activation_bin_width,
                               config.activation_kernel_radius, device=args.device)
    total_slow = total_fast = 0.0
    print(f'{args.dataset}: {len(images)} images {images.shape[1:]}, ROI voxels '
          f'{[int(voxel_features.roi_mask(im).sum()) for im in images]}, device {args.device}, '
          f'binWidth {config.activation_bin_width}, grey levels '
          f'{[int(voxel_features.discretize(im, voxel_features.roi_mask(im), config.activation_bin_width).max()) for im in images]}')
    for method, name, params in CASES:
        for index, image in enumerate(images):
            fast_s, fast = timed(lambda: voxel_features.feature_map(
                image, method, name, params, config.activation_bin_width, config.activation_kernel_radius,
                device=args.device), args.repeats, args.device)
            if args.skip_pyradiomics:
                slow_s, diff = float('nan'), float('nan')
            else:
                slow_s, slow = timed(lambda: pyradiomics_map(owner, image, method, name, params), 1, 'cpu')
                diff = compare(slow, fast)[1]
            total_slow += slow_s
            total_fast += fast_s
            label = f"{method} {name} {' '.join(f'{k}={v}' for k, v in params.items())}"
            print(f'{label:<40} img{index}  pyradiomics {slow_s:8.2f}s  fast {fast_s:7.3f}s  '
                  f'x{slow_s / fast_s:7.1f}  rel diff {diff:.2g}', flush=True)
    print(f'\ntotal: pyradiomics {total_slow:.1f}s, fast {total_fast:.2f}s, speed-up x{total_slow / total_fast:.1f}')


if __name__ == '__main__':
    main()
