"""Vuong et al.'s RFAM (engines/vuong_rfam.py, config.activation_method = 'vuong').

* Local = global: a patch covering the whole image gives exactly the classifier's global
  feature vector (generate_features) for every config and feature -- the paper's
  requirement that local and global features share discretisation and definition.
* Patches are non-overlapping, placed to cover the ROI with the fewest patches, and
  patches below the ROI-fraction threshold are dropped.
* The activation map is binary, constant over each kept patch's ROI pixels, 0 elsewhere.
"""
import math

import numpy as np
import pytest
import torch

from radiomics_saliency import config
from radiomics_saliency.engines import vuong_rfam
from radiomics_saliency.engines.saliency_engine import median_activation
from radiomics_saliency.feature_extraction import generate_features, get_method_features_list
from radiomics_saliency.steps.features import build_extraction_parameters
from tests.conftest import IMAGE_SETS

CONFIGS = build_extraction_parameters(64)


def _kermany():
    images = IMAGE_SETS['kermany']()
    if not images:
        pytest.skip('kermany images not available')
    return images


@pytest.mark.parametrize('index', range(len(CONFIGS)),
                         ids=[f'{k}-{m}' for k, (m, _) in enumerate(CONFIGS)])
def test_whole_image_patch_equals_global_features(index):
    method, params = CONFIGS[index]
    names = get_method_features_list(method)
    for image in _kermany():
        expected = generate_features(image[None], [(method, params)], False).cpu().numpy()[0]
        roi = image > 0
        for column, name in names.items():
            local = vuong_rfam.patch_feature_map(image, method, name, params, patch_size=image.shape[0],
                                                 min_roi_fraction=0.0)
            values = np.unique(local[roi])
            assert values.size == 1, f'{name}: one patch must give one value'
            np.testing.assert_allclose(values[0], expected[column], rtol=1e-5, atol=1e-6,
                                       err_msg=f'{method} {params} {name}')
            assert np.isnan(local[~roi]).all()


def _brute_force_minimum(roi, patch_size):
    rows, cols = roi.shape
    best = None
    for ro in range(patch_size):
        for co in range(patch_size):
            count = 0
            for r in range(ro - patch_size, rows, patch_size):
                for c in range(co - patch_size, cols, patch_size):
                    if roi[max(0, r):max(0, r + patch_size), max(0, c):max(0, c + patch_size)].any():
                        count += 1
            best = count if best is None else min(best, count)
    return best


@pytest.mark.parametrize('patch_size', [3, 7])
def test_patch_tiling(patch_size):
    for image in _kermany()[:2] + list(IMAGE_SETS['non_square']()):
        roi = image > 0
        row_offset, col_offset = vuong_rfam.place_patches(roi, patch_size)
        rows, cols = roi.shape
        covering = [(r, c) for r in range(row_offset - patch_size, rows, patch_size)
                    for c in range(col_offset - patch_size, cols, patch_size)
                    if roi[max(0, r):max(0, r + patch_size), max(0, c):max(0, c + patch_size)].any()]
        assert len(covering) == _brute_force_minimum(roi, patch_size)

        kept = vuong_rfam.patches(roi, patch_size, 1 / 3)
        minimum = math.ceil(patch_size * patch_size / 3)
        owner = np.zeros(roi.shape, dtype=int)
        for r0, r1, c0, c1 in kept:
            assert r1 - r0 <= patch_size and c1 - c0 <= patch_size
            assert roi[r0:r1, c0:c1].sum() >= minimum
            owner[r0:r1, c0:c1] += 1
        assert owner.max() <= 1, 'patches overlap'
        # Every ROI pixel is either in a kept patch or in a patch dropped for too few ROI pixels.
        all_patches = vuong_rfam.patches(roi, patch_size, 0.0)
        dropped = [p for p in all_patches if p not in kept]
        assert all(roi[r0:r1, c0:c1].sum() < minimum for r0, r1, c0, c1 in dropped)
        covered = np.zeros(roi.shape, dtype=bool)
        for r0, r1, c0, c1 in all_patches:
            covered[r0:r1, c0:c1] = True
        assert covered[roi].all()


def test_activation_map_is_binary_and_patchwise_constant():
    image = _kermany()[0]
    roi = image > 0
    method, params = CONFIGS[0]
    local = vuong_rfam.patch_feature_map(image, method, 'Contrast', params, 7, 1 / 3)
    threshold = float(np.nanmedian(local))
    activated = median_activation(local, image, threshold)
    assert set(np.unique(activated)) <= {0.0, 1.0}
    assert 0 < activated[roi].mean() < 1
    assert not activated[~roi].any()
    for r0, r1, c0, c1 in vuong_rfam.patches(roi, 7, 1 / 3):
        assert np.unique(activated[r0:r1, c0:c1][roi[r0:r1, c0:c1]]).size == 1
    # Pixels of dropped patches have no value and are never activated.
    assert not activated[np.isnan(local)].any()
