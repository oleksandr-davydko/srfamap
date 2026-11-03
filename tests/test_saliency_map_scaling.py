"""SRFAMap scales each texture-matrix map by its largest magnitude before summing them, so
every per-matrix map lies in [-1, 1] and keeps its sign (dividing by the maximum flipped an
all-negative map and pushed a mostly-negative one far below -1)."""
from types import SimpleNamespace

import numpy as np
import torch

from radiomics_saliency.engines import saliency_engine

MAPS = [np.array([[-4.0, -2.0], [-1.0, 0.0]]),      # all non-positive
        np.array([[-6.0, 1.0], [2.0, 3.0]]),        # magnitude set by the negative side
        np.array([[0.5, 1.0], [-0.25, 0.0]])]       # magnitude set by the positive side


def _generator(monkeypatch):
    gen = saliency_engine.SaliencyMapGenerator.__new__(saliency_engine.SaliencyMapGenerator)
    gen.default_n_steps = 4
    gen.feature_configs = [(f'm{i}', {}) for i in range(len(MAPS))]
    gen.device = torch.device('cpu')
    gen.profile_enabled = False
    gen.vectorizer = SimpleNamespace(
        transform_batch=lambda matrices: torch.zeros(len(matrices), 1),
        inverse_transform=lambda attributions: [torch.zeros(1, 1) for _ in MAPS])
    gen._attribute_batch = lambda inputs, targets, n_steps: inputs
    maps = {f'm{i}': m for i, m in enumerate(MAPS)}
    monkeypatch.setattr(saliency_engine, 'get_texture_matrices', lambda image, configs: None)
    monkeypatch.setattr(saliency_engine, 'prepare_radiomics_rs_image', lambda image: image)
    monkeypatch.setattr(saliency_engine, 'prepare_radiomics_rs_attributions', lambda a: a)
    monkeypatch.setattr(saliency_engine, 'get_mapping_method',
                        lambda method, **parameters: lambda image, attributions: maps[method].copy())
    return gen


def test_each_matrix_map_is_scaled_by_its_largest_magnitude(monkeypatch):
    gen = _generator(monkeypatch)
    out = gen.generate_saliency_maps(np.zeros((1, 2, 2), dtype='float32'), [0])
    expected = sum(m / np.abs(m).max() for m in MAPS)
    np.testing.assert_allclose(out[0], expected, rtol=1e-6)


def test_all_negative_map_keeps_its_sign(monkeypatch):
    gen = _generator(monkeypatch)
    out = gen.generate_saliency_maps(np.zeros((1, 2, 2), dtype='float32'), [0])
    # the summed map is at most len(MAPS) in magnitude, and the strongly negative corner stays negative
    assert np.abs(out).max() <= len(MAPS) + 1e-6
    assert out[0][0, 0] < 0
