import numpy as np
import pytest
import torch
from sklearn.metrics import matthews_corrcoef

from experiments.diagnostics import inner_cv_pilot as pilot
from radiomics_saliency import config


@pytest.fixture
def settings():
    saved = (config.mlp_hidden_size, config.mlp_hidden_layers, config.mlp_dropout, config.train_batch_size, config.device)
    config.mlp_hidden_size, config.mlp_hidden_layers, config.mlp_dropout = 8, 2, 0.0
    config.train_batch_size, config.device = 10, torch.device('cpu')
    yield torch.device('cpu')
    (config.mlp_hidden_size, config.mlp_hidden_layers, config.mlp_dropout, config.train_batch_size, config.device) = saved


def patients(n=46, images=10):
    groups = np.repeat(np.arange(n), images)
    labels = np.repeat((np.arange(n) % 3 > 0).astype(int), images)
    return labels, groups


def test_folds_never_split_a_patient_and_use_every_patient_once():
    labels, groups = patients()
    folds = pilot.patient_folds(labels, groups, 5, 0)
    assert len(folds) == 5
    for train, dev in folds:
        assert not set(groups[train]) & set(groups[dev])
        assert set(labels[dev]) == {0, 1}
    assert sorted(np.concatenate([dev for _, dev in folds]).tolist()) == list(range(len(labels)))


def test_repeats_draw_different_folds():
    labels, groups = patients()
    a, b = pilot.patient_folds(labels, groups, 5, 0), pilot.patient_folds(labels, groups, 5, 1)
    assert any(set(x[1]) != set(y[1]) for x, y in zip(a, b))


def test_scale_comes_from_the_training_rows_only():
    features = torch.tensor([[1.], [3.], [100.]])
    m, s = pilot.fit_scale(features, np.array([0, 1]))
    assert m.item() == 2 and s.item() == 1


def test_scale_floors_a_constant_feature():
    assert pilot.fit_scale(torch.ones(4, 1), np.arange(4))[1].item() == pytest.approx(1e-6)


def test_batches_are_the_trainers():
    indices = np.arange(368)
    expected = np.array_split(indices, 368 // 60)
    assert all(np.array_equal(a, b) for a, b in zip(pilot.batches_of(indices, 60), expected))


def test_mcc_matches_sklearn_row_by_row():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 40)
    predicted = rng.integers(0, 2, (6, 40))
    assert np.allclose(pilot.binary_mcc(predicted, labels), [matthews_corrcoef(labels, p) for p in predicted])


def test_mcc_of_a_single_class_prediction_is_zero():
    assert pilot.binary_mcc(np.ones(6, dtype=int), np.array([0, 1, 0, 1, 1, 0])) == 0


def test_length_ignores_a_lucky_epoch():
    curve = np.r_[np.zeros(10), 1.0, np.zeros(39), np.full(21, 0.5), np.zeros(29)]
    assert 50 < pilot.pick_length(curve, 21) <= 71


def test_length_is_one_based_and_can_minimise():
    assert pilot.pick_length([3., 2., 1., 2.], 1, higher_is_better=False) == 3
    assert pilot.pick_length([1., 2., 3.], 1) == 3


def test_stability_rule():
    assert pilot.lengths_stable([100, 120, 150])
    assert not pilot.lengths_stable([100, 120, 300])


def test_dev_curve_has_one_value_per_epoch_and_is_reproducible(settings):
    rng = np.random.default_rng(0)
    features = torch.tensor(rng.normal(size=(40, 3)), dtype=torch.float)
    labels = (features[:, 0] > 0).long().numpy()
    train, dev = np.arange(30), np.arange(30, 40)
    a, loss = pilot.dev_curve(features, labels, train, dev, 4, 1, settings)
    b, _ = pilot.dev_curve(features, labels, train, dev, 4, 1, settings)
    assert a.shape == loss.shape == (4,) and np.array_equal(a, b)


def test_dev_curve_does_not_see_dev_labels(settings):
    rng = np.random.default_rng(0)
    features = torch.tensor(rng.normal(size=(40, 3)), dtype=torch.float)
    labels = (features[:, 0] > 0).long().numpy()
    train, dev = np.arange(30), np.arange(30, 40)
    flipped = labels.copy()
    flipped[dev] = 1 - flipped[dev]
    a = pilot.dev_curve(features, labels, train, dev, 3, 1, settings)[0]
    b = pilot.dev_curve(features, flipped, train, dev, 3, 1, settings)[0]
    assert np.allclose(a, -b)


def test_final_model_learns_and_averaging_one_epoch_is_the_last_weights(settings):
    rng = np.random.default_rng(0)
    features = torch.tensor(rng.normal(size=(40, 3)), dtype=torch.float)
    labels = (features[:, 0] > 0).long().numpy()
    last, averaged = pilot.train_final(features, labels, features[:5], 3, 1, settings, 0.0)
    assert last.shape == (5, 2) and torch.allclose(last, averaged)


def test_averaging_uses_the_last_share_of_the_epochs(settings, monkeypatch):
    rng = np.random.default_rng(0)
    features = torch.tensor(rng.normal(size=(20, 3)), dtype=torch.float)
    labels = (features[:, 0] > 0).long().numpy()
    calls = []
    real = pilot.train_epoch

    def counted(*a):
        real(*a)
        calls.append(1)
    monkeypatch.setattr(pilot, 'train_epoch', counted)
    last, averaged = pilot.train_final(features, labels, features[:5], 10, 1, settings, 0.2)
    assert len(calls) == 10 and not torch.allclose(last, averaged)
