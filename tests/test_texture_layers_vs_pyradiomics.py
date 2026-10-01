"""The torch texture-feature layers must reproduce PyRadiomics on identical matrices.

Every texture configuration the pipeline uses is checked, one matrix at a time and as a
batch: Integrated Gradients evaluates the layers on batches of interpolation steps, and
a layer that is right per example but mixes examples within a batch (as the GLCM layer
once did) corrupts every attribution while training -- one image at a time -- looks fine.
"""
import numpy as np
import pytest
import torch

from radiomics_saliency.feature_extraction import get_method_features_list, method_to_layer_dict
from radiomics_saliency.steps.features import build_extraction_parameters
from tests.pyradiomics_reference import REFERENCE

CONFIGS = list(enumerate(build_extraction_parameters(64)))
IDS = [f'{k}-{m}-' + '-'.join(f'{a}{v}' for a, v in p.items() if a != 'omit_zeros') for k, (m, p) in CONFIGS]
METHODS = sorted({m for _, (m, _) in CONFIGS})

# The layers run in float32 against PyRadiomics' float64; MCC is additionally an
# iterative eigen-solve. A feature passes if it is within RTOL of PyRadiomics, or within
# ATOL of the largest magnitude that feature takes across the test matrices (so features
# that cross zero, e.g. ClusterShade, are not held to a relative bound at zero).
RTOL, ATOL = 2e-4, 1e-6


def _layer(method):
    return method_to_layer_dict[method]()


def _names(method):
    return list(get_method_features_list(method).values())


def _reference(method, matrices):
    return np.stack([REFERENCE[method](m, _names(method)) for m in matrices])


def _assert_matches(ours, ref, method, what):
    ours = np.asarray(ours, dtype=np.float64)
    scale = np.abs(ref).max(axis=0, keepdims=True)
    bad = ~(np.abs(ours - ref) <= RTOL * np.abs(ref) + ATOL * scale)
    if bad.any():
        lines = []
        for col in np.unique(np.where(bad)[1]):
            row = np.where(bad[:, col])[0][0]
            lines.append(f'  {_names(method)[col]}: ours {ours[row, col]:.6g} vs PyRadiomics '
                         f'{ref[row, col]:.6g} (matrix {row}, {bad[:, col].sum()}/{len(ref)} matrices off)')
        pytest.fail(f'{method} {what} differs from PyRadiomics:\n' + '\n'.join(lines))


@pytest.mark.parametrize('k,cfg', CONFIGS, ids=IDS)
def test_single_matrix_matches_pyradiomics(k, cfg, matrices_by_config):
    method, matrices = cfg[0], matrices_by_config[k]
    layer = _layer(method)
    with torch.no_grad():
        ours = np.stack([layer(torch.tensor(m, dtype=torch.float32).unsqueeze(0))[0].numpy()
                         for m in matrices])
    _assert_matches(ours, _reference(method, matrices), method, 'single-matrix output')


@pytest.mark.parametrize('k,cfg', CONFIGS, ids=IDS)
def test_batch_matches_pyradiomics(k, cfg, matrices_by_config):
    method, matrices = cfg[0], matrices_by_config[k]
    with torch.no_grad():
        ours = _layer(method)(torch.tensor(np.stack(matrices), dtype=torch.float32)).numpy()
    assert ours.shape == (len(matrices), len(_names(method)))
    _assert_matches(ours, _reference(method, matrices), method, 'batched output')


@pytest.mark.parametrize('k,cfg', CONFIGS, ids=IDS)
def test_batch_equals_single(k, cfg, matrices_by_config):
    method = cfg[0]
    layer = _layer(method)
    batch = torch.tensor(np.stack(matrices_by_config[k]), dtype=torch.float32)
    with torch.no_grad():
        batched = layer(batch)
        single = torch.cat([layer(batch[r:r + 1]) for r in range(len(batch))])
    torch.testing.assert_close(batched, single, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize('k,cfg', CONFIGS, ids=IDS)
def test_interpolation_path_is_finite(k, cfg, matrices_by_config):
    """Expected Gradients pushes a batch of baseline->input interpolations through the
    layer and back-propagates; neither the features nor the gradient may go non-finite."""
    method, matrices = cfg[0], matrices_by_config[k]
    start = torch.tensor(matrices[0], dtype=torch.float32)
    end = torch.tensor(matrices[-1], dtype=torch.float32)
    alphas = torch.linspace(0.0, 1.0, 16).reshape(-1, 1, 1)
    path = (start + alphas * (end - start)).requires_grad_(True)
    features = _layer(method)(path)
    grad, = torch.autograd.grad(features.sum(), path)
    assert torch.isfinite(features).all(), f'{method}: non-finite features on the path'
    assert torch.isfinite(grad).all(), f'{method}: non-finite gradient on the path'


@pytest.mark.parametrize('method', METHODS)
def test_degenerate_matrices_are_finite(method, matrices_by_config):
    """Empty and single-entry matrices (fully masked or flat regions) must give finite
    features and gradients, not NaN that nan_to_num would later hide in training."""
    shape = next(matrices_by_config[k][0].shape for k, (m, _) in CONFIGS if m == method)
    degenerate = torch.zeros((3,) + shape)
    degenerate[1, 10, 0] = 5.0
    if method == 'ngtdm':
        degenerate[1, 10, 1] = 1.0
        degenerate[2, 10] = torch.tensor([3.0, 0.5, 2.0])
        degenerate[2, 30] = torch.tensor([3.0, 0.5, 1.0])
    else:
        degenerate[2, 10, 1] = 3.0
    degenerate.requires_grad_(True)
    features = _layer(method)(degenerate)
    grad, = torch.autograd.grad(features.sum(), degenerate)
    assert torch.isfinite(features).all(), f'{method}: non-finite features on degenerate input'
    assert torch.isfinite(grad).all(), f'{method}: non-finite gradient on degenerate input'
