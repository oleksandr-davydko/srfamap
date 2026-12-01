"""The radiomics_rs + torch RFAM backend (engines/voxel_features.py).

GLCM and GLRLM use the classifier's own definitions (one GLCM offset, horizontal runs):

* a kernel covering the whole image gives exactly the classifier's matrix
  (radiomics_rs ``glcm`` / ``glrlm``);
* each GLCM offset equals PyRadiomics' C matrix for that one angle (radiomics.cMatrices
  with ``kernelRadius`` and the voxel coordinates), symmetrised;
* map values equal PyRadiomics' feature code (tests/pyradiomics_reference.py) evaluated
  on the voxel's matrix, for every feature, at sampled voxels.

GLSZM, GLDM and NGTDM follow PyRadiomics: per-voxel matrices equal cMatrices cell for
cell, and whole maps equal the pipeline's PyRadiomics extractor
(SaliencyMapGenerator._build_activation_extractor + _place_feature_map).

An exhaustive whole-map comparison for those three was run once with a separate script that is
not part of this repository.
"""
import logging
import types

import numpy as np
import pytest
import radiomics_rs as r
import SimpleITK as sitk
import torch
from radiomics.featureextractor import RadiomicsFeatureExtractor
from radiomics import cMatrices

from radiomics_saliency import config
from radiomics_saliency.engines import voxel_features
from radiomics_saliency.engines.saliency_engine import SaliencyMapGenerator, _place_feature_map
from radiomics_saliency.feature_extraction import get_method_features_list
from radiomics_saliency.steps.features import build_extraction_parameters
from tests.conftest import IMAGE_SETS

logging.getLogger('radiomics').setLevel(logging.ERROR)

RADIUS = config.activation_kernel_radius
# PyRadiomics' discretisation (bins anchored at the ROI minimum) at binWidth 5: the
# comparisons are about matrices and formulas, and PyRadiomics' dense GLCMs at binWidth 1
# (~230 levels) cost ~20 s and gigabytes per 64px map.
BIN_WIDTH = 5
ANCHOR = 'roi_min'


@pytest.fixture(autouse=True)
def _pyradiomics_bin_width(monkeypatch):
    # _build_activation_extractor reads the bin width from config.
    monkeypatch.setattr(config, 'activation_bin_width', BIN_WIDTH)


def _discretised(set_name):
    images = IMAGE_SETS[set_name]()
    if not images:
        pytest.skip(f'{set_name} images not available')
    result = []
    for image in images:
        mask = voxel_features.roi_mask(image)
        result.append((voxel_features.discretize(image, mask, BIN_WIDTH, ANCHOR), mask))
    return result


def _voxels(mask, step=7):
    """Every ``step``-th ROI voxel: enough to cover interior and edge kernels."""
    return np.argwhere(mask)[::step].astype(np.int64)


GLCM_OFFSETS = [(0, 1), (0, 2), (0, 3), (45, 1), (90, 1), (135, 1), (90, 3)]
GLCM_VECTORS = {0: (0, 1), 45: (1, 1), 90: (1, 0), 135: (1, -1)}


def _global_glcm(compact, kernel_levels, count, ng):
    """A voxel's compact GLCM scattered onto levels 1..Ng (index = level - 1)."""
    np.testing.assert_array_equal(compact[count:], 0)
    np.testing.assert_array_equal(compact[:, count:], 0)
    local = kernel_levels[:count].astype(np.int64) - 1
    full = np.zeros((ng, ng), dtype=np.float64)
    full[local[:, None], local[None, :]] = compact[:count, :count]
    return full


@pytest.mark.parametrize('set_name', ['kermany', 'non_square', 'synthetic64'])
@pytest.mark.parametrize('angle,distance', GLCM_OFFSETS)
def test_glcm_matrices_equal_pyradiomics_single_angle(set_name, angle, distance):
    for levels, mask in _discretised(set_name):
        coords = _voxels(mask)
        ng = int(levels.max())
        compact, kernel_levels = r.region_glcm(levels, voxel_features.kernel_boxes(coords, RADIUS, levels.shape), angle, distance)
        counts = r.region_level_counts(levels, voxel_features.kernel_boxes(coords, RADIUS, levels.shape))
        theirs, angles = cMatrices.calculate_glcm(levels.astype(np.int32), mask, np.array([distance]), ng,
                                                  False, 0, RADIUS, coords.T.copy())
        vector = np.array(GLCM_VECTORS[angle]) * distance
        match = [a for a in range(len(angles)) if (angles[a] == vector).all() or (angles[a] == -vector).all()]
        assert len(match) == 1
        theirs = theirs[..., match[0]]
        theirs = theirs + theirs.transpose(0, 2, 1)
        for v in range(len(coords)):
            np.testing.assert_array_equal(_global_glcm(compact[v], kernel_levels[v], counts[v], ng), theirs[v])


@pytest.mark.parametrize('set_name', ['kermany', 'non_square'])
@pytest.mark.parametrize('angle,distance', GLCM_OFFSETS)
def test_glcm_whole_image_kernel_is_classifier_matrix(set_name, angle, distance):
    """With a kernel covering the image, a voxel's GLCM is the classifier's GLCM of the
    discretised image."""
    for levels, mask in _discretised(set_name):
        ng = int(levels.max())
        coords = np.argwhere(mask)[:1].astype(np.int64)
        compact, kernel_levels = r.region_glcm(levels, voxel_features.kernel_boxes(coords, max(levels.shape), levels.shape), angle, distance)
        count = r.region_level_counts(levels, voxel_features.kernel_boxes(coords, max(levels.shape), levels.shape))[0]
        classifier = r.glcm(levels.astype(np.uint8), angle, distance, True).astype(np.float64)
        np.testing.assert_array_equal(_global_glcm(compact[0], kernel_levels[0], count, ng),
                                      classifier[1:ng + 1, 1:ng + 1])


@pytest.mark.parametrize('set_name', ['kermany', 'non_square'])
def test_glrlm_whole_image_kernel_is_classifier_matrix(set_name):
    for levels, mask in _discretised(set_name):
        ng = int(levels.max())
        radius = max(levels.shape)
        coords = np.argwhere(mask)[:1].astype(np.int64)
        ours = r.region_glrlm(levels, voxel_features.kernel_boxes(coords, radius, levels.shape), ng)[0]
        classifier = r.glrlm(levels.astype(np.uint8), True).astype(np.float64)
        width = levels.shape[1]
        np.testing.assert_array_equal(ours[:, width:], 0)
        np.testing.assert_array_equal(ours[:, :width], classifier[1:ng + 1, :width])


def _horizontal_runs(levels, r0, r1, c0, c1, ng, width):
    matrix = np.zeros((ng, width))
    for y in range(r0, r1 + 1):
        run_level, length = 0, 0
        for x in range(c0, c1 + 1):
            g = levels[y, x]
            if g != 0 and g == run_level:
                length += 1
                continue
            if run_level:
                matrix[run_level - 1, length - 1] += 1
            run_level, length = g, 1
        if run_level:
            matrix[run_level - 1, length - 1] += 1
    return matrix


@pytest.mark.parametrize('set_name', ['kermany', 'non_square', 'synthetic64'])
def test_glrlm_matrices_are_horizontal_kernel_runs(set_name):
    for levels, mask in _discretised(set_name):
        coords = _voxels(mask, step=23)
        ng = int(levels.max())
        ours = r.region_glrlm(levels, voxel_features.kernel_boxes(coords, RADIUS, levels.shape), ng)
        rows, cols = levels.shape
        for v, (y, x) in enumerate(coords):
            expected = _horizontal_runs(levels, max(0, y - RADIUS), min(rows - 1, y + RADIUS),
                                        max(0, x - RADIUS), min(cols - 1, x + RADIUS), ng, 2 * RADIUS + 1)
            np.testing.assert_array_equal(ours[v], expected)


@pytest.mark.parametrize('angle,distance', [(0, 1), (0, 3), (135, 1)])
def test_glcm_feature_values_equal_pyradiomics_formulas(angle, distance):
    from tests import pyradiomics_reference
    names = list(get_method_features_list('glcm').values())
    image = IMAGE_SETS['kermany']()[0]
    mask = voxel_features.roi_mask(image)
    levels = voxel_features.discretize(image, mask, BIN_WIDTH, ANCHOR)
    ng = int(levels.max())
    coords = _voxels(mask, step=97)
    compact, kernel_levels = r.region_glcm(levels, voxel_features.kernel_boxes(coords, RADIUS, levels.shape), angle, distance)
    counts = r.region_level_counts(levels, voxel_features.kernel_boxes(coords, RADIUS, levels.shape))
    maps = {n: voxel_features.feature_map(image, 'glcm', n, {'angle': angle, 'distance': distance},
                                          BIN_WIDTH, RADIUS, anchor=ANCHOR) for n in names}
    for v, (y, x) in enumerate(coords):
        matrix = _global_glcm(compact[v], kernel_levels[v], counts[v], ng)
        expected = pyradiomics_reference.glcm(matrix, names, ng=ng)
        ours = np.array([maps[n][y, x] for n in names])
        np.testing.assert_allclose(ours, expected, rtol=2e-5, atol=1e-6, err_msg=f'voxel {(y, x)}')


def test_glrlm_feature_values_equal_pyradiomics_formulas():
    from tests import pyradiomics_reference
    names = list(get_method_features_list('glrlm').values())
    image = IMAGE_SETS['kermany']()[0]
    mask = voxel_features.roi_mask(image)
    levels = voxel_features.discretize(image, mask, BIN_WIDTH, ANCHOR)
    coords = _voxels(mask, step=97)
    matrices = r.region_glrlm(levels, voxel_features.kernel_boxes(coords, RADIUS, levels.shape), int(levels.max()))
    maps = {n: voxel_features.feature_map(image, 'glrlm', n, {}, BIN_WIDTH, RADIUS, anchor=ANCHOR) for n in names}
    for v, (y, x) in enumerate(coords):
        expected = pyradiomics_reference.glrlm(matrices[v].astype(np.float64), names)
        ours = np.array([maps[n][y, x] for n in names])
        np.testing.assert_allclose(ours, expected, rtol=2e-5, atol=1e-6, err_msg=f'voxel {(y, x)}')


@pytest.mark.parametrize('set_name', ['kermany', 'non_square', 'synthetic64'])
def test_glszm_matrices(set_name):
    for levels, mask in _discretised(set_name):
        coords = _voxels(mask)
        ng = int(levels.max())
        ours = r.region_glszm(levels, voxel_features.kernel_boxes(coords, RADIUS, levels.shape), ng)
        theirs = cMatrices.calculate_glszm(levels.astype(np.int32), mask, ng, int(mask.sum()),
                                           False, 0, RADIUS, coords.T.copy())
        width = min(ours.shape[2], theirs.shape[2])
        np.testing.assert_array_equal(ours[..., width:], 0)
        np.testing.assert_array_equal(theirs[..., width:], 0)
        np.testing.assert_array_equal(ours[..., :width], theirs[..., :width])


@pytest.mark.parametrize('set_name', ['kermany', 'non_square', 'synthetic64'])
@pytest.mark.parametrize('alpha,delta', [(1, 3), (2, 3), (1, 5), (2, 5)])
def test_gldm_matrices(set_name, alpha, delta):
    for levels, mask in _discretised(set_name):
        coords = _voxels(mask)
        ng = int(levels.max())
        ours = r.region_gldm(levels, voxel_features.kernel_boxes(coords, RADIUS, levels.shape), ng, alpha, delta, 'ring')
        theirs = cMatrices.calculate_gldm(levels.astype(np.int32), mask, np.array([delta]), ng, alpha,
                                          False, 0, RADIUS, coords.T.copy())
        np.testing.assert_array_equal(theirs[..., ours.shape[2]:], 0)
        np.testing.assert_array_equal(ours, theirs[..., :ours.shape[2]])


@pytest.mark.parametrize('set_name', ['kermany', 'non_square', 'synthetic64'])
@pytest.mark.parametrize('delta', [1, 2, 3])
def test_ngtdm_matrices(set_name, delta):
    for levels, mask in _discretised(set_name):
        coords = _voxels(mask)
        ng = int(levels.max())
        ours = r.region_ngtdm(levels, voxel_features.kernel_boxes(coords, RADIUS, levels.shape), ng, delta, 'ring')
        theirs = cMatrices.calculate_ngtdm(levels.astype(np.int32), mask, np.array([delta]), ng,
                                           False, 0, RADIUS, coords.T.copy())
        np.testing.assert_array_equal(ours[..., 0], theirs[..., 0])
        np.testing.assert_allclose(ours[..., 2], theirs[..., 1], rtol=1e-6, atol=1e-5)


MAP_CASES = [
    ('glszm', 'ZonePercentage', {}),
    ('glszm', 'LargeAreaHighGrayLevelEmphasis', {}),
    ('gldm', 'DependenceVariance', {'alpha': 2, 'delta': 3}),
    ('gldm', 'SmallDependenceEmphasis', {'alpha': 1, 'delta': 5}),
    ('ngtdm', 'Busyness', {'delta': 2}),
    ('ngtdm', 'Strength', {'delta': 1}),
]


@pytest.fixture(scope='module')
def kermany_image():
    images = IMAGE_SETS['kermany']()
    if not images:
        pytest.skip('kermany images not available')
    return images[0]


@pytest.mark.parametrize('method,name,params', MAP_CASES, ids=[f'{m}-{n}' for m, n, _ in MAP_CASES])
def test_maps_match_pyradiomics_extractor(kermany_image, method, name, params):
    image = kermany_image
    owner = types.SimpleNamespace(activation_extractors={})
    extractor = SaliencyMapGenerator._build_activation_extractor(owner, method, name, params)
    mask = voxel_features.roi_mask(image).astype('uint8')
    result = extractor.execute(sitk.GetImageFromArray(image), sitk.GetImageFromArray(mask), voxelBased=True)
    key = f'original_{method}_{name}'
    expected = _place_feature_map(sitk.GetArrayFromImage(result[key]), result[key], image)

    ours = voxel_features.feature_map(image, method, name, params, BIN_WIDTH, RADIUS, device='cpu', anchor=ANCHOR)

    assert ours.shape == expected.shape
    np.testing.assert_array_equal(np.isnan(ours), np.isnan(expected))
    np.testing.assert_allclose(ours, expected, rtol=1e-5, atol=1e-6, equal_nan=True)


FOUR_ANGLES = (0, 45, 90, 135)


@pytest.fixture(scope='module')
def angle_mean_case():
    """Kermany sample 0 at distance 1: our four single-angle GLCMs per ROI voxel, their
    mean, and PyRadiomics' voxel-based maps of every GLCM feature computed on the
    angle-combined matrix (``weightingNorm='no_weighting'`` sums the per-angle matrices
    before normalising, which after normalisation is the mean)."""
    images = IMAGE_SETS['kermany']()
    if not images:
        pytest.skip('kermany images not available')
    image = images[0]
    mask = voxel_features.roi_mask(image)
    levels = voxel_features.discretize(image, mask, BIN_WIDTH, ANCHOR)
    coords = np.argwhere(mask).astype(np.int64)
    per_angle = [r.region_glcm(levels, voxel_features.kernel_boxes(coords, RADIUS, levels.shape), angle, 1) for angle in FOUR_ANGLES]
    # The compact level axis is the kernel's levels, whatever the offset, so the four
    # matrices of a voxel line up cell for cell.
    for _, kernel_levels in per_angle[1:]:
        np.testing.assert_array_equal(kernel_levels, per_angle[0][1])
    mean = np.mean([p for p, _ in per_angle], axis=0)

    extractor = RadiomicsFeatureExtractor()
    extractor.disableAllFeatures()
    extractor.settings.update({'symmetricalGLCM': True, 'binWidth': BIN_WIDTH, 'kernelRadius': RADIUS,
                               'distances': [1], 'weightingNorm': 'no_weighting'})
    extractor.enableFeaturesByName(glcm=[])
    result = extractor.execute(sitk.GetImageFromArray(image), sitk.GetImageFromArray(mask.astype('uint8')),
                               voxelBased=True)
    maps = {key.split('_')[-1]: _place_feature_map(sitk.GetArrayFromImage(value), value, image)
            for key, value in result.items() if key.startswith('original_glcm_')}
    return image, mask, levels, coords, per_angle, mean, maps


def test_four_angle_mean_glcm_equals_pyradiomics_combined_matrix(angle_mean_case):
    """Matrices: the mean of our four GLCMs, normalised, equals PyRadiomics' four C
    matrices symmetrised, summed over angles (no_weighting) and normalised."""
    _, mask, levels, coords, per_angle, mean, _ = angle_mean_case
    ng = int(levels.max())
    counts = r.region_level_counts(levels, voxel_features.kernel_boxes(coords, RADIUS, levels.shape))
    theirs, angles = cMatrices.calculate_glcm(levels.astype(np.int32), mask, np.array([1]), ng,
                                              False, 0, RADIUS, coords.T.copy())
    assert len(angles) == 4
    theirs = (theirs + theirs.transpose(0, 2, 1, 3)).sum(axis=3)
    kernel_levels = per_angle[0][1]
    for v in range(len(coords)):
        ours = _global_glcm(mean[v], kernel_levels[v], counts[v], ng)
        np.testing.assert_allclose(ours / ours.sum(), theirs[v] / theirs[v].sum(), rtol=1e-12, atol=0)


@pytest.mark.parametrize('name', list(get_method_features_list('glcm').values()))
def test_four_angle_mean_glcm_features_equal_pyradiomics(angle_mean_case, name):
    """Features: every GLCM feature of the mean matrix, computed by the backend, equals
    PyRadiomics' voxel-based map on the angle-combined matrix."""
    image, mask, levels, coords, per_angle, mean, maps = angle_mean_case
    P = torch.from_numpy(mean).to(torch.float64)
    kernel_levels = torch.from_numpy(per_angle[0][1].astype(np.int64)).to(torch.float64)
    values = voxel_features._glcm_values(P, kernel_levels, int(levels.max()), name).numpy()
    ours = np.zeros(image.shape, dtype=np.float32)
    ours[coords[:, 0], coords[:, 1]] = values
    expected = maps[name]
    assert np.unique(expected[mask]).size > 1, 'reference map is degenerate'
    np.testing.assert_array_equal(np.isnan(ours), np.isnan(expected))
    np.testing.assert_allclose(ours, expected, rtol=1e-5, atol=1e-6, equal_nan=True)


@pytest.mark.parametrize('index', [k for k, (m, _) in enumerate(build_extraction_parameters(64)) if m in ('glcm', 'glrlm')])
def test_sliding_whole_image_kernel_equals_classifier_features_at_bin_width_1(index):
    """With binWidth 1 and zero-anchored bins (the production setting) a kernel covering
    the image gives the classifier's global GLCM / GLRLM features -- the values SRFAMap
    attributes. One voxel through the calls feature_map makes (a whole-image kernel for
    every voxel would take minutes). Kermany samples 0 and 1 have real background; sample
    2 has none, so roi_mask drops its corner pixel, which the global feature includes."""
    from radiomics_saliency.feature_extraction import generate_features
    method, params = build_extraction_parameters(64)[index]
    for image in IMAGE_SETS['kermany']()[:2]:
        mask = voxel_features.roi_mask(image)
        assert mask.sum() == (image > 0).sum()
        expected = generate_features(image[None], [(method, params)], False).cpu().numpy()[0]
        levels = voxel_features.discretize(image, mask, 1, 'zero')
        voxel = np.argwhere(mask)[:1].astype(np.int64)
        radius = max(image.shape)
        if method == 'glcm':
            P, kernel_levels = r.region_glcm(levels, voxel_features.kernel_boxes(voxel, radius, levels.shape), params['angle'], params['distance'])
            ng = voxel_features.grey_level_count(image, mask, 1, 'zero')
            assert ng == 256
            ours = {name: voxel_features._glcm_values(torch.from_numpy(P).double(),
                                                       torch.from_numpy(kernel_levels.astype(np.int64)).double(),
                                                       ng, name).item()
                    for name in get_method_features_list('glcm').values()}
        else:
            P = torch.from_numpy(r.region_glrlm(levels, voxel_features.kernel_boxes(voxel, radius, levels.shape), int(levels.max()))).double()
            row = voxel_features._LAYERS['glrlm'](P)[0]
            ours = {name: row[column].item() for column, name in get_method_features_list('glrlm').items()}
        for column, name in get_method_features_list(method).items():
            np.testing.assert_allclose(ours[name], expected[column], rtol=2e-5, atol=1e-6,
                                       err_msg=f'{method} {params} {name}')
