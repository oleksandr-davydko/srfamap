"""--grey-levels quantisation (review weakness 5, 2026-10-27) and its feature stamp."""
import json

import numpy as np
import pytest

from radiomics_saliency import config, training
from radiomics_saliency.preprocessing import quantise_grey_levels


def test_tissue_maps_onto_1_to_L_and_background_stays_0():
    img = np.arange(256, dtype=np.uint8).reshape(16, 16)
    q = quantise_grey_levels(img, 64)
    assert q.dtype == np.uint8
    assert q[img == 0].tolist() == [0]                      # background kept
    assert q[img > 0].min() == 1 and q.max() == 64          # no tissue pixel becomes background
    assert np.unique(q[img > 0]).size == 64                 # all 64 levels used
    assert np.all(np.diff(q.reshape(-1)[1:].astype(int)) >= 0)   # order preserved
    # equal-width bins: 255 tissue values over 64 levels -> 3 or 4 values per level
    assert set(np.bincount(q[img > 0])[1:].tolist()) <= {3, 4}


def test_256_is_unchanged_and_invalid_levels_are_refused():
    img = np.random.default_rng(0).integers(0, 256, (8, 8)).astype(np.uint8)
    np.testing.assert_array_equal(quantise_grey_levels(img, 256), img)
    for bad in (1, 257):
        with pytest.raises(ValueError):
            quantise_grey_levels(img, bad)


def test_features_from_another_grey_level_setting_are_refused(tmp_path, monkeypatch):
    (tmp_path / 'features_cache.pt').write_text('x')
    from radiomics_saliency.feature_extraction import FEATURE_VERSION
    (tmp_path / 'feature_version.json').write_text(json.dumps({'feature_version': FEATURE_VERSION}))
    monkeypatch.setattr(config, 'grey_levels', 256)
    training._check_feature_version(str(tmp_path), False)        # old stamp = 256: accepted
    monkeypatch.setattr(config, 'grey_levels', 64)
    with pytest.raises(RuntimeError):
        training._check_feature_version(str(tmp_path), False)
    (tmp_path / 'feature_version.json').write_text(
        json.dumps({'feature_version': FEATURE_VERSION, 'grey_levels': 64}))
    training._check_feature_version(str(tmp_path), False)
