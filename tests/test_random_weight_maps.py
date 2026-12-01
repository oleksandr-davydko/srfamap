"""config.randomize_weights: SRFAMap train/dev/test maps from a re-initialised model, for KAR on
random-weight maps (2026-11-19, model randomisation). The trained model predicts the labels, the
weights are reset in memory, nothing is trained, and the maps are stamped with the split's seed."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from radiomics_saliency import config
from radiomics_saliency.engines.saliency_engine import check_saliency_cache, saliency_meta_path, saliency_settings
from radiomics_saliency.pipeline import driver
from radiomics_saliency.steps import randomization


@pytest.fixture(autouse=True)
def plain_config(monkeypatch):
    monkeypatch.setattr(config, 'randomize_weights', None)
    monkeypatch.setattr(config, 'random_weights_seed', None)
    monkeypatch.setattr(config, 'isolate_feature', None)


def test_weight_seed_per_split(monkeypatch):
    assert randomization.weight_seed('/out/liver_rand/0') is None
    monkeypatch.setattr(config, 'randomize_weights', 'split')
    seeds = [randomization.weight_seed(f'/out/liver_rand/{s}') for s in range(20)]
    assert len(set(seeds)) == 20                                          # a network of its own per split
    assert seeds[3] == randomization.weight_seed('/elsewhere/liver_rand/3')  # tree/split only, as training seeds
    assert seeds[3] != randomization.weight_seed('/out/tb_rand/3')
    monkeypatch.setattr(config, 'randomize_weights', 5)
    assert randomization.weight_seed('/out/liver_rand/0') == 5


def test_meta_stamp_and_guard(tmp_path, monkeypatch):
    cache = tmp_path / 'maps' / 'train_saliency_raw.npy'
    cache.parent.mkdir()
    np.save(cache, np.zeros((1, 4, 4), dtype='float32'))
    trained = saliency_settings(32, 'logit', 1)
    assert 'random_weights_seed' not in trained
    json.dump(trained, open(saliency_meta_path(str(cache)), 'w'))
    check_saliency_cache(str(cache))
    monkeypatch.setattr(config, 'random_weights_seed', 1234)
    random = saliency_settings(32, 'logit', 1)
    assert random['random_weights_seed'] == 1234
    for expected in (None, random):                 # a trained model's map is refused for random weights
        with pytest.raises(RuntimeError, match='random_weights_seed'):
            check_saliency_cache(str(cache), expected)
    json.dump(random, open(saliency_meta_path(str(cache)), 'w'))
    check_saliency_cache(str(cache))
    check_saliency_cache(str(cache), random)
    monkeypatch.setattr(config, 'random_weights_seed', 99)       # another split's seed
    with pytest.raises(RuntimeError, match='random_weights_seed'):
        check_saliency_cache(str(cache))
    monkeypatch.setattr(config, 'random_weights_seed', None)     # and a random map for a trained one
    for expected in (None, saliency_settings(32, 'logit', 1)):
        with pytest.raises(RuntimeError, match='random_weights_seed'):
            check_saliency_cache(str(cache), expected)


def _fixture(tmp_path, monkeypatch):
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(2, 4), torch.nn.ReLU(), torch.nn.Linear(4, 2))
    trained = {k: v.clone() for k, v in model.state_dict().items()}
    events = []

    def is_trained():
        return all(torch.equal(v, trained[k]) for k, v in model.state_dict().items())

    trainer = SimpleNamespace(
        train_indices=np.arange(3), val_indices=np.arange(3, 4),
        eval_model_by_indices=lambda idx: (events.append(('predict', is_trained())) or [0] * len(idx), {}, ''),
        eval_test_model=lambda: (events.append(('predict', is_trained())) or [1, 0], {'mcc': 0.0}, ''))

    def fake_dispatch(step, **kwargs):
        if step == 'train':
            assert kwargs['skip_training'] is True
            return model, trainer, torch.zeros(4, 2), torch.zeros(2, 2), None, None
        events.append((step, is_trained(), config.random_weights_seed))
        assert kwargs['predicted_labels_test'] == [1, 0]                # the trained model's labels
        return None, None, None

    monkeypatch.setattr(driver.router, 'dispatch', fake_dispatch)
    monkeypatch.setattr(driver.saliency_step, 'build_generator',
                        lambda m, *a, **k: events.append(('generator', is_trained())) or SimpleNamespace(model=m))
    args = (np.zeros((4, 8, 8), 'uint8'), np.array([0, 1, 1, 0]), np.arange(3), np.arange(3, 4),
            np.zeros((2, 8, 8), 'uint8'), np.array([[1], [0]]), 'cpu')
    split = tmp_path / 'liver_rand' / '4'
    split.mkdir(parents=True)
    return args, str(split), events


def test_saliency_step_builds_maps_with_random_weights(tmp_path, monkeypatch):
    args, split, events = _fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(config, 'randomize_weights', 'split')
    driver.run_single_step('saliency', *args, split, model_type_name='mlp')
    seed = randomization.weight_seed(split)
    # train/dev/test predicted by the trained weights; then reset (random model's own test MCC
    # taken), and the generator and the saliency step see only the random weights
    assert events[:3] == [('predict', True)] * 3
    assert events[3] == ('predict', False)
    assert events[4:] == [('generator', False), ('saliency', False, seed)]
    record = json.load(open(f'{split}/random_weights.json'))
    assert record['random_weights_seed'] == seed and record['layers_reset'] == 2


def test_trained_maps_unchanged_without_the_flag(tmp_path, monkeypatch):
    args, split, events = _fixture(tmp_path, monkeypatch)
    driver.run_single_step('saliency', *args, split, model_type_name='mlp')
    assert all(e[1] for e in events) and events[-1] == ('saliency', True, None)
    assert not (tmp_path / 'liver_rand' / '4' / 'random_weights.json').exists()


@pytest.mark.parametrize('step', ['rfam', 'metrics', 'occlusion', 'randomization'])
def test_other_steps_refused(tmp_path, monkeypatch, step):
    args, split, events = _fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(config, 'randomize_weights', 3)
    with pytest.raises(ValueError, match='--step saliency only'):
        driver.run_single_step(step, *args, split, model_type_name='mlp')
    assert events == []


def test_pipeline_never_trains_with_random_weights(tmp_path, monkeypatch):
    args, split, events = _fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(config, 'randomize_weights', 'split')
    for extra in ({'skip_training': False, 'run_metrics': False},                   # would train
                  {'skip_training': True, 'run_metrics': True},                     # metrics: unstamped caches
                  {'skip_training': True, 'run_metrics': False, 'roar_map': 'activation'}):
        with pytest.raises(ValueError, match='never trains'):
            driver.run_pipeline(*args, split, model_type_name='mlp', **extra)
    assert events == []
