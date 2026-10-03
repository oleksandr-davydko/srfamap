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
