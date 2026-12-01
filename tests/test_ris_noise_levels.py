"""Relative Input Stability noise follows the grey-level range (2026-11-08): sigma is in grey
levels of a 256-level image, scaled by L / 256 and clipped to [1, L] on a --grey-levels L tree,
and a failed SRFAMap re-explanation fails the metrics job instead of becoming an RIS value."""
from types import SimpleNamespace

import numpy as np
import pytest

from radiomics_saliency import config
from radiomics_saliency.engines.saliency_engine import ris_noise_settings, rounded_gaussian_noise
from radiomics_saliency.steps.metrics import saliency_explainer


def test_256_levels_keep_sigma_and_the_8_bit_clip(monkeypatch):
    monkeypatch.setattr(config, 'grey_levels', 256)
    monkeypatch.setattr(config, 'ris_noise_sigma', 10.0)
    assert ris_noise_settings() == {'sigma': 10.0, 'top': 255}


def test_64_levels_scale_sigma_and_clip_to_the_top_level(monkeypatch):
    monkeypatch.setattr(config, 'grey_levels', 64)
    monkeypatch.setattr(config, 'ris_noise_sigma', 10.0)
    assert ris_noise_settings() == {'sigma': 2.5, 'top': 64}


def test_noise_stays_in_tissue_and_in_range():
    np.random.seed(0)
    arr = np.tile(np.array([0, 1, 32, 64], dtype='float64'), (1, 500))
    out = rounded_gaussian_noise(arr, None, sigma=20.0, top=64, upper_bound=1.0)
    assert np.all(out[arr == 0] == 0)
    tissue = out[arr > 0]
    assert tissue.min() >= 1 and tissue.max() <= 64 and np.all(tissue == np.rint(tissue))
    assert (out[arr == 32] != 32).mean() > 0.9


def test_default_top_is_255():
    np.random.seed(1)
    out = rounded_gaussian_noise(np.full((1, 2000), 250.0), None, sigma=20.0)
    assert out.max() == 255


def test_a_failed_re_explanation_raises():
    def boom(*args, **kwargs):
        raise RuntimeError('CUDA out of memory')
    generator = SimpleNamespace(generate_saliency_maps=boom)
    with pytest.raises(RuntimeError, match='out of memory'):
        saliency_explainer(generator)(None, np.zeros((1, 1, 4, 4)), np.array([0]))


def test_the_re_explanation_has_the_quantus_shape():
    generator = SimpleNamespace(generate_saliency_maps=lambda images, targets, **k: np.ones((1, 4, 4), 'float32'))
    assert saliency_explainer(generator)(None, np.zeros((1, 1, 4, 4)), np.array([0])).shape == (1, 1, 4, 4)
