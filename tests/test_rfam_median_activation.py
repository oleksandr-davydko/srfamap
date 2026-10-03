"""Vuong et al.'s median activation (config.activation_median_threshold) and the RFAM
cache names that keep thresholded / radiomics_rs maps apart from the PyRadiomics raw
maps of existing archives."""
import types

import numpy as np
import pytest
import torch

from radiomics_saliency import config
from radiomics_saliency.engines import rfam_engine
from radiomics_saliency.engines.saliency_engine import SaliencyMapGenerator, median_activation


def test_median_activation_is_binary_over_roi():
    image = np.array([[0, 5, 5], [5, 5, 5]], dtype=np.uint8)
    feature_map = np.array([[9.0, 3.0, 2.0], [np.nan, 2.5, 1.0]], dtype=np.float32)
    activated = median_activation(feature_map, image, threshold=2.0)
    # Outside the ROI (pixel 0,0) and NaN stay 0; strictly larger than the median is 1.
    np.testing.assert_array_equal(activated, [[0, 1, 0], [0, 1, 0]])
    assert activated.dtype == np.float32


def test_training_median_is_unstandardised():
    """Medians are of (x - mean) / std features; the threshold is back in feature units."""
    raw = torch.tensor([[1.0, 10.0], [3.0, 30.0], [8.0, 20.0]])
    mean = raw.mean(0, keepdim=True)
    std = raw.std(0, unbiased=False, keepdim=True)
    medians, _ = ((raw - mean) / std).median(dim=0)
    owner = types.SimpleNamespace(feature_mean=mean, feature_std=std)
    for index in range(2):
        value = SaliencyMapGenerator._raw_training_median(owner, medians, index)
        assert value == pytest.approx(float(raw[:, index].median()), rel=1e-6)


@pytest.mark.parametrize('settings,suffix', [
    (dict(activation_backend='pyradiomics', activation_bin_width=5), 'rank2_raw.npy'),
    (dict(activation_backend='pyradiomics', activation_bin_width=5, activation_median_threshold=True), 'rank2_binary.npy'),
    (dict(activation_backend='pyradiomics', activation_bin_width=1), 'rank2_pyrad_bw1_r3_raw.npy'),
    (dict(activation_backend='radiomics_rs', activation_bin_width=1), 'rank2_rs_bw1_r3_raw.npy'),
    (dict(activation_backend='radiomics_rs', activation_bin_width=5, activation_median_threshold=True),
     'rank2_rs_bw5_r3_binary.npy'),
    (dict(activation_method='vuong', vuong_patch_size=7), 'rank2_vuong_p7_binary.npy'),
    (dict(activation_method='vuong', vuong_patch_size=3), 'rank2_vuong_p3_binary.npy'),
])
def test_rank_file_names_encode_every_rfam_setting(monkeypatch, settings, suffix):
    defaults = dict(activation_method='sliding', activation_backend='pyradiomics', activation_bin_width=5,
                    activation_kernel_radius=3, activation_median_threshold=False, vuong_patch_size=7)
    for key, value in {**defaults, **settings}.items():
        monkeypatch.setattr(config, key, value)
    assert rfam_engine.rank_file_path('m', 'test', 2) == f'm/maps/test_activation_{suffix}'
