"""steps/randomization.py and experiments/exp4_model_randomisation/model_randomization_compare.py."""
import json
import math
import os

import numpy as np
import pytest
import torch

from radiomics_saliency.engines.saliency_engine import saliency_settings
from radiomics_saliency.steps import randomization

from experiments.exp4_model_randomisation import model_randomization_compare as compare


class FakeGenerator:
    """Maps are a fixed function of the model's first weights, so they follow the weights."""
    attribution_mode, eg_samples, eg_baseline_offset = 'logit', 1, 0

    def __init__(self, model):
        self.model, self.seen = model, []

    def generate_saliency_maps(self, images, targets, n_steps=None, batch_size=4):
        self.seen.append(np.asarray(targets).tolist())
        w = self.model[0].weight.detach().numpy().ravel()[:images[0].size].reshape(images[0].shape)
        return (images * w).astype('float32')


class FakeTrainer:
    def __init__(self, n):
        self.n = n

    def eval_test_model(self):
        return [0] * self.n, {'mcc': 0.0}, ''


def setup(tmp_path, n=6, tamper=False):
    torch.manual_seed(1)
    model = torch.nn.Sequential(torch.nn.Linear(16, 4), torch.nn.ReLU(), torch.nn.Dropout(0.5), torch.nn.Linear(4, 2))
    generator = FakeGenerator(model)
    images = np.random.default_rng(0).uniform(1, 2, size=(n, 4, 4)).astype('float32')
    labels = np.array([0, 1] * (n // 2))
    split = tmp_path / 'tree' / '3'
    (split / 'maps').mkdir(parents=True)
    cached = generator.generate_saliency_maps(images, labels)
    if tamper:
        cached = np.random.default_rng(5).normal(size=cached.shape).astype('float32')
    np.save(split / 'maps' / 'test_saliency_raw.npy', cached)
    (split / 'maps' / 'test_saliency_raw_meta.json').write_text(json.dumps(saliency_settings(32, 'logit', 1, 0)))
    torch.save(model.state_dict(), split / 'weights.pth')
    generator.seen.clear()
    return model, generator, images, labels, split, cached


def test_randomize_weights_changes_every_layer_reproducibly_and_keeps_the_model_object():
    model = torch.nn.Sequential(torch.nn.Linear(5, 4), torch.nn.ReLU(), torch.nn.Linear(4, 2))
    before = [p.detach().clone() for p in model.parameters()]
    assert randomization.randomize_weights(model, 0) == 2
    first = [p.detach().clone() for p in model.parameters()]
    assert all(not torch.equal(a, b) for a, b in zip(before, first))
    randomization.randomize_weights(model, 0)
    assert all(torch.equal(a, b) for a, b in zip(first, model.parameters()))
    randomization.randomize_weights(model, 1)
    assert not torch.equal(first[0], next(model.parameters()))


def test_randomize_weights_refuses_a_model_with_nothing_to_reset():
    with pytest.raises(RuntimeError):
        randomization.randomize_weights(torch.nn.Sequential(torch.nn.ReLU()), 0)


def test_run_explains_the_trained_labels_with_random_weights_and_touches_nothing_else(tmp_path):
    model, generator, images, labels, split, cached = setup(tmp_path)
    weights = (split / 'weights.pth').read_bytes()
    maps_before = (split / 'maps' / 'test_saliency_raw.npy').read_bytes()
    out = randomization.run(images, labels, generator, FakeTrainer(len(labels)), str(split), check_images=2,
                            randomization_seed=7, randomization_dir=str(tmp_path / 'rand'))
    assert generator.seen == [labels[:2].tolist(), labels.tolist()]       # the trained model's labels
    assert out.shape == cached.shape and not np.allclose(out, cached)
    assert not model.training
    assert (split / 'weights.pth').read_bytes() == weights
    assert (split / 'maps' / 'test_saliency_raw.npy').read_bytes() == maps_before
    saved = tmp_path / 'rand' / 'tree' / '3' / 'test_saliency_random_seed7.npy'
    assert np.array_equal(np.load(saved), out)
    meta = json.loads(saved.with_name('test_saliency_random_seed7_meta.json').read_text())
    assert meta['randomization_seed'] == 7 and meta['layers_reset'] == 2 and meta['attribution_mode'] == 'logit'
    assert meta['reproduction_r'] > 0.999 and meta['agreement_with_trained_predictions'] == 0.5


def test_run_stops_before_randomizing_when_the_trained_maps_are_not_reproduced(tmp_path):
    model, generator, images, labels, split, _ = setup(tmp_path, tamper=True)
    before = [p.detach().clone() for p in model.parameters()]
    with pytest.raises(RuntimeError, match='not reproduced'):
        randomization.run(images, labels, generator, FakeTrainer(len(labels)), str(split), randomization_dir=str(tmp_path / 'r'))
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))
    assert not (tmp_path / 'r').exists()


def test_run_refuses_maps_made_under_other_settings(tmp_path):
    _, generator, images, labels, split, _ = setup(tmp_path)
    with pytest.raises(RuntimeError, match='other saliency settings'):
        randomization.run(images, labels, generator, FakeTrainer(len(labels)), str(split), saliency_n_steps=16)


def test_output_dir_defaults_inside_the_split_and_keeps_tree_and_split_elsewhere():
    assert randomization.output_dir('/r/tree/3') == '/r/tree/3/randomization'
    assert os.path.normpath(randomization.output_dir('/r/tree/3/', '/dev/shm/x')) == os.path.normpath('/dev/shm/x/tree/3')


def test_compare_scores_identical_unrelated_and_flipped_maps():
    rng = np.random.default_rng(0)
    trained = rng.normal(size=(64, 64)).astype('float32')
    trained[:8] = 0
    same = compare.image_metrics(trained, trained * 3)
    assert math.isclose(same['pearson'], 1) and same['top10_overlap'] == 1 and same['sign_agreement'] == 1
    flipped = compare.image_metrics(trained, -trained)
    assert math.isclose(flipped['pearson'], -1) and flipped['top10_overlap'] < 0.05
    assert math.isclose(flipped['abs_spearman'], 1)
    unrelated = compare.image_metrics(trained, np.where(trained != 0, rng.normal(size=trained.shape), 0).astype('float32'))
    assert abs(unrelated['pearson']) < 0.1 and abs(unrelated['top10_overlap'] - 0.1) < 0.05
    assert abs(unrelated['sign_agreement'] - unrelated['sign_chance']) < 0.05


def test_compare_control_uses_pixels_tissue_in_both_images():
    rng = np.random.default_rng(1)
    trained, other = rng.normal(size=(16, 16)), rng.normal(size=(16, 16))
    other[:4] = 0
    m = compare.image_metrics(trained, trained, other)
    both = other != 0
    assert math.isclose(m['pearson_mismatched'], np.corrcoef(trained[both], other[both])[0, 1])
