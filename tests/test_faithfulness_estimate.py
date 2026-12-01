"""Faithfulness Estimate on the tissue mask: bands of tissue pixels by attribution, one removed at a time."""
import numpy as np
import pytest
import torch

from radiomics_saliency.engines.faithfulness import faithfulness_estimate, model_predict, tissue_bands


def tissue_image(seed=0, size=20, background=0.6):
    """An image whose top rows are background (0) and the rest tissue grey levels 1..255."""
    rng = np.random.default_rng(seed)
    image = rng.integers(1, 256, size=(size, size)).astype('float64')
    image[:int(size * background)] = 0
    return image


def linear_predict(weights):
    """Logit 1 = sum(w * x), logit 0 = its negative: exactly additive in the pixels."""
    def predict(batch):
        score = (batch * weights).reshape(len(batch), -1).sum(axis=1)
        return np.stack([-score, score], axis=1)
    return predict


def test_bands_are_tissue_only_equal_and_ordered():
    image = tissue_image()
    attribution = np.random.default_rng(1).normal(size=image.shape)
    bands = tissue_bands(image, attribution, 20)
    flat = np.concatenate(bands)
    tissue = np.flatnonzero(image.reshape(-1) > 0)
    assert sorted(flat.tolist()) == tissue.tolist()
    assert max(map(len, bands)) - min(map(len, bands)) <= 1
    values = attribution.reshape(-1)
    assert all(values[a].min() >= values[b].max() for a, b in zip(bands, bands[1:]))


def test_too_little_tissue_gives_nan():
    image = np.zeros((10, 10))
    image[0, :5] = 7
    assert np.isnan(faithfulness_estimate(linear_predict(np.ones((10, 10))), image, image, 1)).all()


def test_an_exact_attribution_of_an_additive_model_scores_one():
    image = tissue_image()
    weights = np.random.default_rng(2).normal(size=image.shape)
    pearson, spearman = faithfulness_estimate(linear_predict(weights), image, weights * image, 1)
    assert pearson == pytest.approx(1.0) and spearman == pytest.approx(1.0)


def test_a_reversed_attribution_scores_minus_one():
    image = tissue_image()
    weights = np.random.default_rng(3).normal(size=image.shape)
    pearson, spearman = faithfulness_estimate(linear_predict(weights), image, -weights * image, 1)
    assert pearson == pytest.approx(-1.0) and spearman == pytest.approx(-1.0)


def test_the_target_logit_is_scored():
    image = tissue_image()
    weights = np.random.default_rng(4).normal(size=image.shape)
    pearson, _ = faithfulness_estimate(linear_predict(weights), image, weights * image, 0)
    assert pearson == pytest.approx(-1.0)


def test_each_band_alone_is_set_to_the_baseline_and_background_is_untouched():
    image = tissue_image()
    attribution = np.random.default_rng(5).normal(size=image.shape)
    seen = {}

    def predict(batch):
        seen['batch'] = batch.copy()
        return np.zeros((len(batch), 2))

    faithfulness_estimate(predict, image, attribution, 1, n_bands=4)
    batch = seen['batch']
    assert len(batch) == 5 and np.array_equal(batch[0], image)
    for k, band in enumerate(tissue_bands(image, attribution, 4), start=1):
        changed = np.flatnonzero(batch[k].reshape(-1) != image.reshape(-1))
        assert changed.tolist() == sorted(band.tolist())
        assert (batch[k].reshape(-1)[band] == 0).all()


def test_a_band_dropping_nothing_gives_nan():
    image = tissue_image()
    assert np.isnan(faithfulness_estimate(lambda b: np.zeros((len(b), 2)), image, image, 1)).all()


def test_model_predict_adds_the_channel_axis():
    seen = {}

    class Model(torch.nn.Module):
        def forward(self, x):
            seen['shape'] = tuple(x.shape)
            return torch.zeros(len(x), 2, dtype=torch.float64)

    out = model_predict(Model())(np.zeros((3, 5, 5)))
    assert seen['shape'] == (3, 1, 5, 5) and out.shape == (3, 2) and out.dtype == np.float32
