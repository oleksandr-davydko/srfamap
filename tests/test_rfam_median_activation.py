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


RFAM_DEFAULTS = dict(activation_method='sliding', activation_backend='radiomics_rs', activation_bin_width=1,
                     activation_kernel_radius=3, activation_median_threshold=False, vuong_patch_size=7,
                     vuong_min_roi_fraction=1 / 3)


@pytest.fixture
def rfam_config(monkeypatch):
    for key, value in RFAM_DEFAULTS.items():
        monkeypatch.setattr(config, key, value)
    return monkeypatch


@pytest.mark.parametrize('options,variant,roar_dir', [
    ({}, 'rs_bw1_r3', 'retrained_rfam1_rs_bw1_r3_postop_p30'),
    (dict(median_threshold=True), 'rs_bw1_r3_bin', 'retrained_rfam1_rs_bw1_r3_bin_postop_p30'),
    (dict(backend='pyradiomics', bin_width=5), '', 'retrained_rfam1_postop_p30'),
    (dict(method='vuong'), 'vuong_p7', 'retrained_rfam1_vuong_p7_postop_p30'),
    (dict(method='vuong', patch_size=3), 'vuong_p3', 'retrained_rfam1_vuong_p3_postop_p30'),
    (dict(method='vuong', min_roi_fraction=0.5), 'vuong_p7_f0.5', 'retrained_rfam1_vuong_p7_f0.5_postop_p30'),
])
def test_variant_names_roar_directories(rfam_config, options, variant, roar_dir):
    from radiomics_saliency.steps import roar_kar_core
    rfam_engine.configure(**options)
    assert rfam_engine.rfam_variant() == variant
    assert roar_kar_core.output_dir('m', 'postop', 30, False, 'activation', 1) == f'm/{roar_dir}'
    # Saliency runs are untouched by the RFAM variant.
    assert roar_kar_core.output_dir('m', 'postop', 30, False, 'saliency', 1) == 'm/retrained_postop_p30'


def test_configure_keeps_config_defaults_for_unset_options(rfam_config):
    rfam_engine.configure()
    for key, value in RFAM_DEFAULTS.items():
        assert getattr(config, key) == value


@pytest.mark.parametrize('options', [
    dict(method='vuong', bin_width=5),
    dict(method='vuong', backend='pyradiomics'),
    dict(patch_size=3),
    dict(method='other'),
])
def test_configure_rejects_meaningless_combinations(rfam_config, options):
    with pytest.raises(ValueError):
        rfam_engine.configure(**options)


def test_global_feature_table_gives_each_index_its_own_config():
    """Each global feature index maps to the method, name and settings of the config it
    came from (a former bug gave every index config 0's settings)."""
    from radiomics_saliency.engines.saliency_engine import global_feature_table
    from radiomics_saliency.feature_extraction import get_method_features_list
    from radiomics_saliency.steps.features import build_extraction_parameters
    configs = build_extraction_parameters(64)
    table = global_feature_table(configs)
    index = 0
    for method, settings in configs:
        for column, name in get_method_features_list(method).items():
            assert table[index] == (method, name, settings)
            index += 1
    assert len(table) == index == 223
    assert table[-1][2] == {'delta': 3, 'omit_zeros': True}
