"""The RFAM feature ranking runs config.activation_ig_steps IG steps (20 since 2026-11-08, 5
before) and every rank cache records them, so a cache ranked another way is refused."""
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from radiomics_saliency import config
from radiomics_saliency.engines import rfam_engine
from radiomics_saliency.engines.saliency_engine import SaliencyMapGenerator


def test_the_ranking_uses_the_configured_steps(monkeypatch):
    seen = {}

    class IG:
        def attribute(self, x, target, n_steps):
            seen['n_steps'] = n_steps
            raise StopIteration

    generator = SimpleNamespace(class_model_integrated_gradients=IG(), _record_time=lambda *a: None)
    monkeypatch.setattr(config, 'activation_ig_steps', 20)
    with pytest.raises(StopIteration):
        SaliencyMapGenerator.rank_activation_features(generator, torch.zeros(3), 1, [1])
    assert seen['n_steps'] == 20


def fake_generator():
    def generate_activation_map(image, features, medians, target, top_features=1, selections=None):
        n = len(selections) if selections is not None else top_features
        return [np.full(image.shape, k, dtype='float32') for k in range(n)], ['glcm Idm'] * n
    return SimpleNamespace(generate_activation_map=generate_activation_map)


def build(tmp_path):
    images = np.ones((2, 4, 4), dtype='uint8')
    return rfam_engine.generate_and_cache_activation_ranks(
        images, np.zeros((2, 3)), np.zeros(2), None, fake_generator(), str(tmp_path), 'test', {1})


def test_a_new_cache_records_the_steps_and_loads_again(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'activation_ig_steps', 20)
    build(tmp_path)
    path = rfam_engine.rank_file_path(str(tmp_path), 'test', 1)
    assert json.load(open(rfam_engine.rank_meta_path(path))) == {'activation_ig_steps': 20}
    assert build(tmp_path)[1].shape == (2, 4, 4)


def test_a_cache_without_the_record_is_an_old_five_step_one_and_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'activation_ig_steps', 20)
    build(tmp_path)
    path = rfam_engine.rank_file_path(str(tmp_path), 'test', 1)
    os.remove(rfam_engine.rank_meta_path(path))
    with pytest.raises(RuntimeError, match='activation_ig_steps'):
        build(tmp_path)
    monkeypatch.setattr(config, 'activation_ig_steps', 5)
    assert build(tmp_path)[1].shape == (2, 4, 4)


def test_a_cache_of_other_steps_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(config, 'activation_ig_steps', 5)
    build(tmp_path)
    monkeypatch.setattr(config, 'activation_ig_steps', 20)
    with pytest.raises(RuntimeError):
        build(tmp_path)
