"""Checkpoint selection on dev MCC (original) vs dev loss (config.selection_criterion)."""
import json

import numpy as np
import pytest
import torch

from radiomics_saliency import config
from radiomics_saliency.models import get_model
from radiomics_saliency.training import ModelTrainer


def _trainer(tmp_path, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(120, 16)).astype('float32')
    x[:, 0] *= 3
    y = (x[:, 0] + 0.5 * rng.normal(size=120) > 0).astype(int)
    torch.manual_seed(seed)
    model = get_model('mlp', 'cpu', 16, 2, hidden_size=16, hidden_layers=2)
    trainer = ModelTrainer(model, 'cpu', torch.from_numpy(x[:100]), y[:100],
                           np.arange(70), np.arange(70, 100),
                           torch.from_numpy(x[100:]), y[100:], str(tmp_path), batch_size=2)
    trainer.patience_value = 15
    return trainer


@pytest.fixture
def criterion():
    saved = config.selection_criterion
    yield
    config.selection_criterion = saved


def test_eval_reports_dev_loss(tmp_path):
    _, metrics, _ = _trainer(tmp_path).eval_model_by_indices(np.arange(70, 100))
    assert np.isfinite(metrics['loss']) and metrics['loss'] > 0


@pytest.mark.parametrize('name', ['mcc', 'loss'])
def test_checkpoint_matches_the_best_dev_score(tmp_path, criterion, name):
    config.selection_criterion = name
    trainer = _trainer(tmp_path)
    trainer.train_model()
    saved = json.load(open(tmp_path / 'validation.json'))
    assert saved[name] == pytest.approx(trainer.best_metric)
    # the reloaded checkpoint reproduces the dev score it was selected on
    _, again, _ = trainer.eval_model_by_indices(trainer.val_indices)
    assert again[name] == pytest.approx(saved[name], abs=1e-6)
    assert (tmp_path / 'test.json').exists()


def test_loss_criterion_always_checkpoints(tmp_path, criterion):
    """Dev loss improves on +inf at the first epoch, so a weights file always comes from a
    selected epoch rather than the 'no epoch improved' fallback."""
    config.selection_criterion = 'loss'
    trainer = _trainer(tmp_path)
    trainer.train_model()
    assert trainer.best_metric < float('inf')


@pytest.fixture
def weighting():
    saved = config.class_weighting
    yield
    config.class_weighting = saved


def test_unweighted_by_default(tmp_path):
    assert config.class_weighting == 'none'
    assert _trainer(tmp_path).class_weights is None


def test_balanced_weights_come_from_training_indices_only(tmp_path, weighting):
    config.class_weighting = 'balanced'
    trainer = _trainer(tmp_path)
    counts = np.bincount(trainer.labels[trainer.train_indices], minlength=2)
    expected = counts.sum() / (2 * counts)
    np.testing.assert_allclose(trainer.class_weights.numpy(), expected, rtol=1e-6)
    # each class then carries the same total weight in the training loss
    totals = counts * trainer.class_weights.numpy()
    assert totals[0] == pytest.approx(totals[1])


def test_balanced_training_runs_and_weights_the_dev_loss(tmp_path, weighting, criterion):
    config.class_weighting = 'balanced'
    config.selection_criterion = 'loss'
    trainer = _trainer(tmp_path)
    trainer.train_model()
    saved = json.load(open(tmp_path / 'validation.json'))
    logits = trainer.model(trainer.data[trainer.val_indices])
    weighted = torch.nn.functional.cross_entropy(
        logits, torch.as_tensor(trainer.labels[trainer.val_indices]),
        weight=trainer.class_weights).item()
    assert saved['loss'] == pytest.approx(weighted, rel=1e-5)


@pytest.fixture
def warmup():
    saved = config.warmup_epochs
    yield
    config.warmup_epochs = saved


def test_no_warmup_by_default():
    assert config.warmup_epochs == 0


@pytest.mark.parametrize('name', ['mcc', 'loss'])
def test_warmup_epochs_are_never_selected(tmp_path, criterion, warmup, name):
    config.selection_criterion = name
    config.warmup_epochs = 25
    trainer = _trainer(tmp_path)
    trainer.train_model()
    saved = json.load(open(tmp_path / 'validation.json'))
    assert saved['epoch'] > 25
    # patience only starts after the warm-up, so training runs at least warm-up + patience
    assert trainer.current_epoch >= 25 + trainer.patience_value


def test_selected_epoch_is_recorded(tmp_path, criterion):
    config.selection_criterion = 'loss'
    trainer = _trainer(tmp_path)
    trainer.train_model()
    assert json.load(open(tmp_path / 'validation.json'))['epoch'] >= 1


def _dropout_rates(model):
    return [m.p for m in model.classification_model if isinstance(m, torch.nn.Dropout)]


def test_dropout_defaults_to_the_original_rate():
    assert config.mlp_dropout == 0.2
    assert _dropout_rates(get_model('mlp', 'cpu', 16, 2, hidden_size=8, hidden_layers=4)) == [0.2] * 3


def test_dropout_follows_config():
    saved = config.mlp_dropout
    try:
        config.mlp_dropout = 0.5
        model = get_model('mlp', 'cpu', 16, 2, hidden_size=8, hidden_layers=4)
        assert _dropout_rates(model) == [0.5] * 3
        # weight shapes are unchanged, so a 0.5 model loads a 0.2 model's state dict
        model.load_state_dict(get_model('mlp', 'cpu', 16, 2, hidden_size=8, hidden_layers=4,
                                        dropout=0.2).state_dict())
    finally:
        config.mlp_dropout = saved


@pytest.fixture
def snapshot():
    saved = config.snapshot_epoch
    yield
    config.snapshot_epoch = saved


def test_snapshot_is_a_candidate_that_later_epochs_must_beat(tmp_path, criterion, warmup, snapshot):
    config.selection_criterion = 'mcc'
    config.warmup_epochs = 25
    config.snapshot_epoch = 10
    trainer = _trainer(tmp_path)
    trainer.train_model()
    saved = json.load(open(tmp_path / 'validation.json'))
    # either the snapshot survived, or a post-warm-up epoch beat it; nothing in between
    assert saved['epoch'] == 10 or saved['epoch'] > 25
    assert saved['mcc'] == pytest.approx(trainer.best_metric)


def test_snapshot_survives_when_nothing_later_beats_it(tmp_path, criterion, warmup, snapshot):
    """A snapshot at a perfect dev score cannot be beaten, so it must be the final model."""
    config.selection_criterion = 'mcc'
    config.warmup_epochs = 25
    config.snapshot_epoch = 10
    trainer = _trainer(tmp_path)
    original = trainer.eval_model_by_indices

    def rigged(indices):
        labels, metrics, report = original(indices)
        if trainer.current_epoch == 10:
            metrics = dict(metrics, mcc=1.0)
        return labels, metrics, report
    trainer.eval_model_by_indices = rigged
    trainer.train_model()
    assert json.load(open(tmp_path / 'validation.json'))['epoch'] == 10


def test_snapshot_outside_warmup_is_rejected(tmp_path, criterion, warmup, snapshot):
    config.warmup_epochs = 5
    config.snapshot_epoch = 10
    with pytest.raises(ValueError):
        _trainer(tmp_path).train_model()
