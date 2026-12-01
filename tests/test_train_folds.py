"""Training on folds of the pool: the fold of lowest dev loss supplies the model, rows and scale."""
import json
import os

import numpy as np
import pytest
import torch

from experiments.diagnostics import inner_cv_pilot as pilot
from radiomics_saliency import config, training
from radiomics_saliency.models import get_model
from radiomics_saliency.pipeline import driver
from radiomics_saliency.training import (FOLDS_FILE, ModelTrainer, check_training_rule, draw_folds, fit_scale,
                                         train_and_evaluate_model)


@pytest.fixture
def settings(monkeypatch):
    names = ('mlp_hidden_size', 'mlp_hidden_layers', 'mlp_dropout', 'train_batch_size', 'train_folds', 'selection_criterion',
             'warmup_epochs', 'snapshot_epoch')
    saved = {k: getattr(config, k) for k in names}
    config.mlp_hidden_size, config.mlp_hidden_layers, config.mlp_dropout, config.train_batch_size = 8, 2, 0.0, 10
    config.train_folds = 3
    # This easy data keeps lowering dev loss, so patience alone would run to the full cap.
    monkeypatch.setattr(training, 'MAX_FOLD_EPOCHS', 25)
    yield
    for k, v in saved.items():
        setattr(config, k, v)


def patients(n=30, images=4):
    groups = np.repeat(np.arange(n), images)
    labels = np.repeat((np.arange(n) % 3 > 0).astype(int), images)
    return labels, groups


def tree(path, seed=0):
    """A split directory with feature caches, so training needs no images."""
    rng = np.random.default_rng(seed)
    labels, groups = patients()
    x = torch.tensor(rng.normal(size=(len(labels), 5)) + labels[:, None] * 1.5 + 3, dtype=torch.float)
    test_labels = np.tile([0, 1], 10)
    x_test = torch.tensor(rng.normal(size=(20, 5)) + test_labels[:, None] * 1.5 + 3, dtype=torch.float)
    provisional = np.arange(80)
    m, s = fit_scale(x, provisional)
    os.makedirs(path, exist_ok=True)
    for name, value in (('features', (x - m) / s), ('test_features', (x_test - m) / s), ('mean', m), ('std', s)):
        torch.save(value, f'{path}/{name}_cache.pt')
    with open(f'{path}/feature_version.json', 'w') as f:
        json.dump({'feature_version': __import__('radiomics_saliency.feature_extraction').feature_extraction.FEATURE_VERSION,
                   'grey_levels': config.grey_levels, 'glszm_max_size': config.glszm_max_size}, f)
    return x, x_test, labels, groups, test_labels, provisional, np.arange(80, len(labels))


def train(path, data, skip=False, **kwargs):
    _, _, labels, groups, test_labels, train_rows, dev_rows = data
    return train_and_evaluate_model(None, labels, train_rows, dev_rows, None, test_labels, None, 'cpu', str(path), 5,
                                    np.array([0, 1]), skip, 'mlp', seed_key='t/0', groups=groups, fold_seed=1, **kwargs)


def test_folds_keep_patients_together_and_cover_the_pool():
    labels, groups = patients()
    folds = draw_folds(labels.reshape(-1, 1), groups, 5, 0)
    assert len(folds) == 5
    for rows, dev in folds:
        assert not set(groups[rows]) & set(groups[dev])
        assert set(labels[dev]) == {0, 1}
    assert sorted(np.concatenate([d for _, d in folds]).tolist()) == list(range(len(labels)))


def test_folds_are_the_pilots():
    labels, groups = patients()
    for ours, theirs in zip(draw_folds(labels, groups, 5, 6), pilot.patient_folds(labels, groups, 5, 6)):
        assert np.array_equal(ours[0], theirs[0]) and np.array_equal(ours[1], theirs[1])


def test_folds_without_patients_are_stratified():
    labels, _ = patients()
    folds = draw_folds(labels, None, 4, 0)
    assert sorted(np.concatenate([d for _, d in folds]).tolist()) == list(range(len(labels)))
    assert all(abs(labels[d].mean() - labels.mean()) < 0.05 for _, d in folds)


def test_the_kept_model_is_the_fold_of_lowest_dev_loss(tmp_path, settings):
    train(tmp_path, tree(tmp_path))
    kept = json.load(open(tmp_path / FOLDS_FILE))
    losses = [r['dev_loss'] for r in kept['folds']]
    assert len(losses) == 3 and kept['chosen'] == int(np.argmin(losses))
    assert json.load(open(tmp_path / 'validation.json'))['loss'] == pytest.approx(min(losses))
    assert not (tmp_path / 'folds').exists()


def test_rows_and_scale_are_the_winners(tmp_path, settings):
    data = tree(tmp_path)
    x, labels, groups = data[0], data[2], data[3]
    _, trainer, features, _, m, s = train(tmp_path, data)
    assert not set(groups[trainer.train_indices]) & set(groups[trainer.val_indices])
    assert len(trainer.train_indices) + len(trainer.val_indices) == len(labels)
    expected_m, expected_s = fit_scale(x, trainer.train_indices)
    assert torch.allclose(m, expected_m, atol=1e-4) and torch.allclose(s, expected_s, atol=1e-4)
    assert torch.allclose(features, (x - expected_m) / expected_s, atol=1e-3)
    assert torch.equal(torch.load(tmp_path / 'mean_cache.pt'), m)


def test_saved_model_gives_the_recorded_scores(tmp_path, settings):
    data = tree(tmp_path)
    _, trainer, *_ = train(tmp_path, data)
    _, metrics, _ = trainer.eval_test_model()
    assert metrics['mcc'] == pytest.approx(json.load(open(tmp_path / 'test.json'))['mcc'])
    kept = json.load(open(tmp_path / FOLDS_FILE))
    assert metrics['mcc'] == pytest.approx(kept['folds'][kept['chosen']]['test_mcc'])
    assert trainer.model_metrics['test']['mcc'] == pytest.approx(metrics['mcc'])


def test_a_later_step_gets_the_same_model_and_rows(tmp_path, settings):
    data = tree(tmp_path)
    _, first, features, *_ = train(tmp_path, data)
    _, again, features_again, *_ = train(tmp_path, data, skip=True)
    assert np.array_equal(first.train_indices, again.train_indices)
    assert np.array_equal(first.val_indices, again.val_indices)
    assert torch.equal(features, features_again)
    assert first.eval_test_model()[0] == again.eval_test_model()[0]


def test_training_is_reproducible(tmp_path, settings):
    a, b = tmp_path / 'a', tmp_path / 'b'
    train(a, tree(a))
    train(b, tree(b))
    assert json.load(open(a / FOLDS_FILE)) == json.load(open(b / FOLDS_FILE))


def test_folds_have_their_own_seeds(tmp_path, settings):
    train(tmp_path, tree(tmp_path))
    seeds = [r['seed'] for r in json.load(open(tmp_path / FOLDS_FILE))['folds']]
    assert len(set(seeds)) == 3


def test_test_labels_do_not_change_the_choice(tmp_path, settings):
    a, b = tmp_path / 'a', tmp_path / 'b'
    data = tree(a)
    tree(b)
    train(a, data)
    train(b, data[:4] + (1 - data[4],) + data[5:])
    assert json.load(open(a / FOLDS_FILE))['chosen'] == json.load(open(b / FOLDS_FILE))['chosen']


def test_fold_rule_ignores_the_single_split_settings(tmp_path, settings):
    config.warmup_epochs, config.snapshot_epoch, config.selection_criterion = 1000, 500, 'mcc'
    train(tmp_path, tree(tmp_path))
    assert all(r['ran'] < 1000 for r in json.load(open(tmp_path / FOLDS_FILE))['folds'])
    assert json.load(open(tmp_path / 'seed.json'))['selection_criterion'] == 'loss'


def test_zero_folds_is_the_single_split_rule(tmp_path, settings):
    config.train_folds, config.warmup_epochs, config.snapshot_epoch, config.selection_criterion = 0, 2, 0, 'mcc'
    data = tree(tmp_path)
    _, trainer, _, _, m, _ = train(tmp_path, data)
    assert not (tmp_path / FOLDS_FILE).exists()
    assert np.array_equal(trainer.train_indices, data[5]) and np.array_equal(trainer.val_indices, data[6])
    assert torch.equal(m, torch.load(tmp_path / 'mean_cache.pt'))
    assert 'seed' in json.load(open(tmp_path / 'seed.json'))


def test_single_split_retrain_drops_a_stale_fold_record(tmp_path, settings):
    data = tree(tmp_path)
    train(tmp_path, data)
    config.train_folds, config.warmup_epochs, config.snapshot_epoch = 0, 2, 0
    train(tmp_path, data)
    assert not (tmp_path / FOLDS_FILE).exists()


def test_a_tree_without_folds_refuses_a_fold_retrain(tmp_path, settings):
    with pytest.raises(RuntimeError, match='--train-folds 0'):
        check_training_rule(str(tmp_path))
    config.train_folds = 0
    check_training_rule(str(tmp_path))


def test_a_fold_tree_refuses_another_rule(tmp_path, settings):
    (tmp_path / FOLDS_FILE).write_text(json.dumps({'n_folds': 3}))
    check_training_rule(str(tmp_path))
    config.train_folds = 0
    with pytest.raises(RuntimeError, match='--train-folds 3'):
        check_training_rule(str(tmp_path))


def test_max_epochs_ends_training(tmp_path):
    rng = np.random.default_rng(0)
    x = torch.tensor(rng.normal(size=(40, 3)), dtype=torch.float)
    y = (x[:, 0] > 0).long().numpy()
    model = get_model('mlp', 'cpu', 3, 2, hidden_size=8, hidden_layers=2)
    trainer = ModelTrainer(model, 'cpu', x, y, np.arange(30), np.arange(30, 40), x[:6], y[:6], str(tmp_path), 10)
    trainer.train_model(by_loss=True, warmup=0, snapshot=0, max_epochs=3)
    assert trainer.current_epoch == 3


def test_later_steps_use_the_winners_rows(tmp_path, monkeypatch):
    """Maps, predictions and medians must come from the rows the model was trained on, not
    from the rows the entry point drew."""
    images = np.zeros((6, 4, 4), dtype='uint8')
    labels = np.array([0, 1, 0, 1, 0, 1])

    class Trainer:
        train_indices, val_indices = np.array([3, 4, 5]), np.array([0, 1, 2])

        def eval_model_by_indices(self, rows):
            return list(rows), {}, ''

        def eval_test_model(self):
            return [0], {}, ''

    seen = {}

    def dispatch(step, **kwargs):
        if step == 'train':
            return None, Trainer(), torch.zeros(6, 2), torch.zeros(1, 2), None, None
        seen.update(kwargs)

    monkeypatch.setattr(driver.router, 'dispatch', dispatch)
    monkeypatch.setattr(driver.saliency_step, 'build_generator', lambda *a, **k: None)
    monkeypatch.setattr(driver.features_step, 'build_extraction_parameters', lambda width: None)
    images[3:] = 7
    driver.run_single_step('saliency', images, labels, np.array([0, 1, 2]), np.array([3, 4, 5]), images[:1], labels[:1],
                           'cpu', str(tmp_path), model_type_name='mlp', groups=np.arange(6))
    assert (seen['images_train'] == 7).all() and (seen['images_dev'] == 0).all()
    assert seen['predicted_labels_train'] == [3, 4, 5]
