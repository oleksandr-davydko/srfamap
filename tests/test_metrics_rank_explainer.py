"""Relative Input Stability re-explains each AMM with its own rank (and each control map
with its own control), not always with rank 1, and with the standardised features the
classifier and the RFAM step use."""
from types import SimpleNamespace

import numpy as np
import torch

from radiomics_saliency.steps import metrics

MEAN = torch.tensor([[1.0, 2.0, 3.0]])
STD = torch.tensor([[2.0, 4.0, 0.5]])
RAW = [5.0, 10.0, 4.0]


class FakeGenerator:
    def __init__(self):
        self.selections = []
        self.features = []
        self.wrapped_mlp = SimpleNamespace(mean=MEAN, std=STD)

    def generate_activation_map(self, image, features, medians, target, top_features=1, selections=None):
        self.selections.append(tuple(selections) if selections is not None else ('top', top_features))
        self.features.append(features)
        return [np.zeros(image.shape, dtype='float32')], ['f']

    def compute_map_metrics(self, images, maps, labels, explain_func):
        self.labels = getattr(self, 'labels', []) + [np.asarray(labels).reshape(-1).tolist()]
        if explain_func is not None:
            # as the real one: quantus gets y_batch=labels[i] and hands it to the explainer
            explain_func(None, images[:1].reshape((1, 1) + images.shape[1:]), labels[0])
        n = len(images)
        return {'faithfulnessEstimate': [0.0] * n, 'faithfulnessEstimateSpearman': [0.0] * n,
                'sparseness': [0.0] * n, 'relativeInputStability': [0.0] * n}


def _raw_features(inputs, params, progress):
    return torch.tensor([RAW]).repeat(len(inputs), 1)


def _inputs(n=2, size=6):
    images = np.random.default_rng(0).integers(1, 255, (n, size, size)).astype('uint8')
    maps = {k: np.ones((n, size, size), dtype='float32') for k in (1, 2, 3, 'neg', 'zero')}
    return images, maps


def test_each_amm_is_reexplained_with_its_own_rank(tmp_path, monkeypatch):
    monkeypatch.setattr(metrics, 'generate_features', _raw_features)
    gen = FakeGenerator()
    images, maps = _inputs()
    gen.generate_saliency_maps = lambda images, targets, **kwargs: np.zeros(images.shape, dtype='float32')
    metrics.run(images, np.zeros((2, 1)), None, np.ones_like(images, dtype='float32'), maps,
                np.zeros(2), None, None, gen, None, str(tmp_path))
    assert gen.selections == [(1,), (2,), (3,)]


def test_rfam_metrics_do_not_score_the_srfamap(tmp_path, monkeypatch):
    """2026-11-08: the SRFAMap is scored once per split by run_srfamap (faithfulness_smm.csv);
    the RFAM step scores ranks 1-3 only and never re-explains with the SRFAMap."""
    monkeypatch.setattr(metrics, 'generate_features', _raw_features)
    gen = FakeGenerator()
    images, maps = _inputs()

    def no_srfamap(*args, **kwargs):
        raise AssertionError('the RFAM metrics step re-explained with the SRFAMap')

    gen.generate_saliency_maps = no_srfamap
    metrics.run(images, np.zeros((2, 1)), None, None, maps, np.zeros(2), None, None, gen, None, str(tmp_path))
    assert len(gen.labels) == 3
    (out,) = [p for p in tmp_path.iterdir() if p.name.startswith('faithfulness')]
    header = out.read_text().splitlines()[0]
    assert 'SMM_' not in header and all(f'AMM{r}_FaithfulnessEstimate' in header for r in (1, 2, 3))


def test_control_maps_are_reexplained_with_their_control(tmp_path, monkeypatch):
    monkeypatch.setattr(metrics, 'generate_features', _raw_features)
    gen = FakeGenerator()
    images, maps = _inputs()
    metrics.run(images, np.zeros((2, 1)), None, None, maps, np.zeros(2), None, None, gen, None,
                str(tmp_path), selections=('neg',))
    assert gen.selections == [('neg',)]
    assert (tmp_path / 'faithfulness_rs_bw1_r3_neg.csv').exists() or any(
        p.name.startswith('faithfulness') and p.name.endswith('_neg.csv') for p in tmp_path.iterdir())


def test_metrics_score_the_predicted_class_not_the_true_one(tmp_path, monkeypatch):
    """Every map explains the predicted class, so Faithfulness Correlation and Relative Input
    Stability must target it (until 2026-11-01 the true labels were passed)."""
    monkeypatch.setattr(metrics, 'generate_features', _raw_features)
    true, predicted = np.array([[0], [1]]), np.array([1, 1])
    for selections, calls in (((1, 2, 3), 3), (('neg',), 1)):
        gen = FakeGenerator()
        gen.generate_saliency_maps = lambda images, targets, **kwargs: np.zeros(images.shape, dtype='float32')
        images, maps = _inputs()
        metrics.run(images, true, None, np.ones_like(images, dtype='float32'), maps,
                    predicted, None, None, gen, None, str(tmp_path), selections=selections)
        assert gen.labels == [[1, 1]] * calls, selections


def test_reexplanation_uses_standardised_features(tmp_path, monkeypatch):
    """The RFAM step ranks features on z-scored features; the stability re-explanation must
    too, or it maps a different feature than the stored map (the bug fixed 2026-10-11)."""
    monkeypatch.setattr(metrics, 'generate_features', _raw_features)
    expected = (torch.tensor(RAW) - MEAN[0]) / STD[0]
    for selections in ((1, 2, 3), ('neg',)):
        gen = FakeGenerator()
        gen.generate_saliency_maps = lambda images, targets, **kwargs: np.zeros(images.shape, dtype='float32')
        images, maps = _inputs()
        metrics.run(images, np.zeros((2, 1)), None, np.ones_like(images, dtype='float32'), maps,
                    np.zeros(2), None, None, gen, None, str(tmp_path), selections=selections)
        assert gen.features, selections
        for f in gen.features:
            assert torch.allclose(torch.as_tensor(f, dtype=torch.float32), expected), (selections, f)
