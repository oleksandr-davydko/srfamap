"""NGTDM presence gate and packed Integrated Gradients (Radiomics-ROAR-Methodology.md 9.6).

The hard `n > 0` test in NGTDM made the model output jump at the ends of an IG path, where
no quadrature node lands; the soft gate removes the jump without changing any feature on
real (integer-count) matrices, and the packed rule resolves the steep rise it leaves.
"""
import json

import numpy as np
import pytest
import torch
from captum.attr import IntegratedGradients

from nn.pytorch.radiomics import ngtdm
from nn.pytorch.radiomics.ngtdm import NgtdmFeatures, presence
from radiomics_saliency import config
from radiomics_saliency.engines.saliency_engine import (PackedIntegratedGradients, check_saliency_cache,
                                                        packed_nodes, saliency_meta_path, saliency_settings)


def _ngtdm_matrix(rng, levels):
    """[1, 256, 3] NGTDM rows [n_i, p_i, s_i] with integer counts on ``levels`` only."""
    m = np.zeros((256, 3), dtype='float32')
    m[levels, 0] = rng.integers(1, 60, size=len(levels))
    m[:, 1] = m[:, 0] / m[:, 0].sum()
    m[levels, 2] = rng.uniform(0.5, 40, size=len(levels))
    return torch.from_numpy(m)[None]


@pytest.fixture
def hard_gate(monkeypatch):
    def use_hard():
        monkeypatch.setattr(ngtdm, 'PRESENCE_TAU', 0.0)
    return use_hard


def test_gate_is_exactly_the_hard_test_on_integer_counts():
    n = torch.tensor([0., 1., 2., 7., 4096.], dtype=torch.float32)
    assert presence(n).tolist() == [0., 1., 1., 1., 1.]
    assert presence(n, tau=0).tolist() == [0., 1., 1., 1., 1.]


def test_ngtdm_features_unchanged_on_real_matrices(hard_gate):
    rng = np.random.default_rng(0)
    layer = NgtdmFeatures()
    mats = [_ngtdm_matrix(rng, rng.choice(256, size=k, replace=False)) for k in (3, 40, 180)]
    soft = [layer(m) for m in mats]
    hard_gate()
    hard = [layer(m) for m in mats]
    for a, b in zip(soft, hard):
        assert torch.equal(a, b)


def test_no_jump_at_the_path_start(hard_gate):
    """Baseline lacks levels the input has: with the gate the features move continuously
    away from the baseline; with the hard test they jump in the first infinitesimal step."""
    rng = np.random.default_rng(1)
    b = _ngtdm_matrix(rng, np.arange(10, 51))           # 41 levels
    x = _ngtdm_matrix(rng, np.arange(10, 61))           # 51 levels
    layer = NgtdmFeatures()

    def step(eps):
        f0 = layer(b)
        return ((layer(b + eps * (x - b)) - f0).abs() / (f0.abs() + 1e-6)).max().item()

    assert step(1e-7) < 1e-3
    hard_gate()
    assert step(1e-7) > 1e-2


def test_packed_nodes():
    for power in (1, 3):
        a, w = packed_nodes(32, power)
        assert np.all((a > 0) & (a < 1)) and np.all(np.diff(a) > 0)
        assert w.sum() == pytest.approx(1.0, abs=1e-12)
        assert (w * a ** 3).sum() == pytest.approx(0.25, abs=1e-10)   # int_0^1 a^3 da
    assert packed_nodes(32, 3)[0][0] < 1e-6 < packed_nodes(32, 1)[0][0]


def test_packed_ig_with_power_1_matches_captum_gausslegendre():
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(6, 8), torch.nn.Tanh(), torch.nn.Linear(8, 3))
    x, b = torch.randn(4, 6), torch.randn(4, 6)
    ours = PackedIntegratedGradients(net, power=1).attribute(x, baselines=b, target=2, n_steps=16)
    captum = IntegratedGradients(net).attribute(x, baselines=b, target=2, n_steps=16, method='gausslegendre')
    # Some captum versions return float64 attributions for float32 inputs.
    assert torch.allclose(ours, captum.to(ours.dtype), atol=1e-5)


def test_packed_ig_is_complete_on_a_steep_start():
    """f rises over a ~ 1e-4 at the path start -- the shape the gate gives a level that
    appears: packed nodes recover f(x) - f(b), plain Gauss-Legendre does not."""
    def f(z):
        return (1 - torch.exp(-z / 1e-3)).sum(dim=1, keepdim=True)

    x, b = torch.full((1, 5), 10.0), torch.zeros(1, 5)
    reference = (f(x) - f(b)).item()
    packed = PackedIntegratedGradients(f, power=3).attribute(x, baselines=b, target=0, n_steps=32).sum().item()
    plain = PackedIntegratedGradients(f, power=1).attribute(x, baselines=b, target=0, n_steps=32).sum().item()
    assert packed == pytest.approx(reference, rel=1e-2)
    assert abs(plain - reference) / reference > 0.05


def test_packed_ig_tiles_targets_step_major():
    """Row k*N + i of the expanded batch is node k of example i, as MultiClassIGTarget's
    target tiling (c.repeat) assumes."""
    seen = {}

    def f(z):
        seen['rows'] = z.detach().clone()
        return z.sum(dim=1, keepdim=True)

    x = torch.tensor([[1.0, 1.0], [2.0, 2.0]])
    PackedIntegratedGradients(f, power=3).attribute(x, target=0, n_steps=4)
    rows = seen['rows'].reshape(4, 2, 2)
    assert torch.allclose(rows[:, 1] / rows[:, 0], torch.full((4, 2), 2.0))


def test_saliency_cache_check(tmp_path):
    cache = tmp_path / 'maps' / 'test_saliency_raw.npy'
    cache.parent.mkdir()
    np.save(cache, np.zeros((2, 4, 4), dtype='float32'))
    with pytest.raises(RuntimeError, match='predates'):
        check_saliency_cache(str(cache))
    settings = saliency_settings(32, 'pairwise', 1)
    with open(saliency_meta_path(str(cache)), 'w') as f:
        json.dump(settings, f)
    check_saliency_cache(str(cache))
    check_saliency_cache(str(cache), settings)
    with pytest.raises(RuntimeError, match='other saliency settings'):
        check_saliency_cache(str(cache), saliency_settings(128, 'pairwise', 1))
    old_rule = config.ig_rule
    try:
        config.ig_rule = 'packed' if old_rule == 'gausslegendre' else 'gausslegendre'
        with pytest.raises(RuntimeError, match='other saliency settings'):
            check_saliency_cache(str(cache))
    finally:
        config.ig_rule = old_rule
