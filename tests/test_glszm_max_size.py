"""--glszm-max-size: the classifier GLSZM's zone-size columns, decoupled from the image
width (BloodMNIST zones up to 1,830 px, 2026-10-31)."""
import json

import numpy as np
import pytest
import radiomics_rs as r
import torch

from nn.pytorch.radiomics.glszm import GlszmFeatures
from radiomics_saliency import config, training
from radiomics_saliency.feature_extraction import FEATURE_VERSION, get_feature_number, get_matrix_shape
from radiomics_saliency.steps.features import build_extraction_parameters


def glszm_params(width):
    return [p for m, p in build_extraction_parameters(width) if m == 'glszm'][0]


def test_default_keeps_the_image_width(monkeypatch):
    monkeypatch.setattr(config, 'image_max_width', 64)
    monkeypatch.setattr(config, 'glszm_max_size', 0)
    assert glszm_params(64)['max_size'] == 64
    assert get_matrix_shape('glszm') == (256, 64) and get_feature_number('glszm') == 256 * 64


def test_max_size_widens_only_the_glszm(monkeypatch):
    monkeypatch.setattr(config, 'image_max_width', 64)
    monkeypatch.setattr(config, 'glszm_max_size', 1830)
    assert glszm_params(64)['max_size'] == 1830
    assert get_matrix_shape('glszm') == (256, 1830) and get_feature_number('glszm') == 256 * 1830
    assert get_matrix_shape('glrlm') == (256, 64)            # runs stay bounded by the width


def test_a_large_zone_is_no_longer_clipped_and_maps_back_to_its_pixels():
    image = np.full((64, 64), 7, np.uint8)
    image[:, 32:] = np.arange(64 * 32).reshape(64, 32) % 200 + 20   # right half: tiny zones
    image[:, 31] = 250                                       # separates the 7-zone (64 x 31 = 1984 px)
    zone = 64 * 31
    clipped = r.glszm(image, omit_zeros=True, max_size=64)
    full = r.glszm(image, omit_zeros=True, max_size=2048)
    assert clipped[7, 63] == 1 and full[7, zone - 1] == 1 and full[7, 63] == 0
    lae = lambda m: GlszmFeatures()(torch.from_numpy(m.astype('float32'))[None])[0, 1].item()
    assert lae(full) > 100 * lae(clipped)                    # large area emphasis sees the true size
    attributions = np.zeros((256, 2048), np.float32)
    attributions[7, zone - 1] = 3.0
    pixel_map = r.glszm_saliency_map(image, attributions, True)
    assert np.all(pixel_map[:, :31] == 3.0) and np.all(pixel_map[:, 31:] == 0.0)


def test_features_from_another_max_size_are_refused(tmp_path, monkeypatch):
    (tmp_path / 'features_cache.pt').write_text('x')
    monkeypatch.setattr(config, 'grey_levels', 256)
    (tmp_path / 'feature_version.json').write_text(json.dumps({'feature_version': FEATURE_VERSION}))
    monkeypatch.setattr(config, 'glszm_max_size', 0)
    training._check_feature_version(str(tmp_path), False)    # old stamp = image width: accepted
    monkeypatch.setattr(config, 'glszm_max_size', 1830)
    with pytest.raises(RuntimeError):
        training._check_feature_version(str(tmp_path), False)
    (tmp_path / 'feature_version.json').write_text(
        json.dumps({'feature_version': FEATURE_VERSION, 'glszm_max_size': 1830}))
    training._check_feature_version(str(tmp_path), False)
