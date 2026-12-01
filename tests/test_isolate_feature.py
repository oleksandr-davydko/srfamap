"""config.isolate_feature: SRFAMap attributes through one global feature, the others held at
the explained image's own values (2026-11-11 single-feature experiment)."""
import json

import numpy as np
import pytest
import torch

pytest.importorskip('radiomics_rs')

from radiomics_saliency import config
from radiomics_saliency.engines import saliency_engine
from radiomics_saliency.engines.saliency_engine import (SaliencyMapGenerator, check_saliency_cache,
                                                        saliency_meta_path, saliency_settings)
from radiomics_saliency.feature_extraction import get_high_order_feature_number, get_texture_matrices
from radiomics_saliency.models import RadiomicMatricesVectorizer, RadiomicsMLPExplanationWrapper, get_model
from radiomics_saliency.steps.features import build_extraction_parameters

WIDTH = 24


def _images():
    rng = np.random.default_rng(3)
    out = []
    for _ in range(3):
        image = rng.integers(1, 6, (WIDTH, WIDTH)).astype('uint8')
        image[:, :5] = 0
        out.append(image)
    return out


@pytest.fixture
def setup(monkeypatch):
    monkeypatch.setattr(config, 'image_max_width', WIDTH)
    monkeypatch.setattr(config, 'glszm_max_size', 0)
    monkeypatch.setattr(config, 'isolate_feature', None)
    configs = build_extraction_parameters(WIDTH)
    vectorizer = RadiomicMatricesVectorizer(configs)
    x = vectorizer.transform_batch([get_texture_matrices(i, configs) for i in _images()]).to(torch.float)
    n = sum(get_high_order_feature_number(m) for m, _ in configs)
    raw = RadiomicsMLPExplanationWrapper(torch.nn.Identity(), configs, torch.zeros(1, n), torch.ones(1, n))
    with torch.no_grad():
        features = raw(x)
    mean, std = features.mean(0, keepdim=True), features.std(0, keepdim=True).clamp_min(1e-3)
    torch.manual_seed(0)
    model = get_model('mlp', torch.device('cpu'), n, 2, hidden_size=16, hidden_layers=2, dropout=0.0).eval()
    return configs, x, model, mean, std


def _wrapper(setup, k, monkeypatch):
    configs, x, model, mean, std = setup
    monkeypatch.setattr(config, 'isolate_feature', k)
    return RadiomicsMLPExplanationWrapper(model, configs, mean, std)


def _config_of(configs, k):
    """(config index, its slice of the vectorised matrices) holding global feature k."""
    start = 0
    for j, (method, _) in enumerate(configs):
        stop = start + get_high_order_feature_number(method)
        if start <= k < stop:
            break
        start = stop
    probe = RadiomicsMLPExplanationWrapper(torch.nn.Identity(), configs, torch.zeros(1), torch.ones(1))
    offsets = probe.layer_offsets + [None]
    return j, slice(offsets[j], offsets[j + 1])


@pytest.mark.parametrize('k', [0, 130, 220])
def test_output_equals_full_model_at_the_image(setup, monkeypatch, k):
    configs, x, model, mean, std = setup
    full = RadiomicsMLPExplanationWrapper(model, configs, mean, std)
    iso = _wrapper(setup, k, monkeypatch)
    for row in range(x.shape[0]):
        iso.set_isolation_context(x[row:row + 1])
        assert torch.allclose(iso(x[row:row + 1]), full(x[row:row + 1]), atol=1e-6)


@pytest.mark.parametrize('k', [0, 130, 220])
def test_gradient_reaches_only_the_features_matrix(setup, monkeypatch, k):
    configs, x, _, _, _ = setup
    iso = _wrapper(setup, k, monkeypatch)
    image, other = x[0:1], x[1:2]
    iso.set_isolation_context(image)
    point = (0.5 * (image + other)).requires_grad_(True)       # a point on the IG path
    iso(point)[0, 1].backward()
    _, inside = _config_of(configs, k)
    grad = point.grad[0]
    outside = torch.ones_like(grad, dtype=torch.bool)
    outside[inside] = False
    assert (grad[outside] == 0).all()
    assert grad[inside].abs().sum() > 0


def test_off_is_the_plain_wrapper(setup):
    configs, x, model, mean, std = setup
    w = RadiomicsMLPExplanationWrapper(model, configs, mean, std)
    w.set_isolation_context(x[0:1])
    assert w.isolation_context is None
    assert torch.equal(w(x), model(w.standardised_features(x)))


def test_needs_a_context_and_one_image(setup, monkeypatch):
    _, x, _, _, _ = setup
    iso = _wrapper(setup, 0, monkeypatch)
    with pytest.raises(RuntimeError, match='isolation context'):
        iso(x[0:1])
    with pytest.raises(ValueError, match='one image'):
        iso.set_isolation_context(x)


def test_completeness_against_the_feature_at_the_reference(setup, monkeypatch):
    configs, x, model, mean, std = setup
    k = 0
    monkeypatch.setattr(config, 'isolate_feature', k)
    generator = SaliencyMapGenerator(model, None, configs, torch.device('cpu'), mean, std,
                                     attribution_mode='logit', eg_samples=1, n_steps=64)
    generator.baseline_pool = x[2:3]
    image = _images()[0]
    with torch.no_grad():
        target = int(generator.wrapped_mlp.model(generator.wrapped_mlp.standardised_features(x[0:1])).argmax())
    record = generator.compute_completeness([image], [target])[0]
    # reference by hand: the full model with feature k alone moved to the reference's value
    w = generator.wrapped_mlp
    with torch.no_grad():
        own, ref = w.standardised_features(x[0:1]), w.standardised_features(x[2:3])
        moved = own.clone()
        moved[0, k] = ref[0, k]
        expected = (model(own)[0, target] - model(moved)[0, target]).item()
    assert record['reference'] == pytest.approx(expected, rel=1e-4, abs=1e-5)
    assert record['attribution_sum'] == pytest.approx(expected, rel=5e-2, abs=1e-3)
    maps = generator.generate_saliency_maps(np.asarray([image]), [target], batch_size=1)
    assert maps.shape == (1, WIDTH, WIDTH) and np.isfinite(maps).all()


def test_meta_stamp_and_guard(tmp_path, monkeypatch):
    cache = tmp_path / 'maps' / 'test_saliency_raw.npy'
    cache.parent.mkdir()
    np.save(cache, np.zeros((1, 4, 4), dtype='float32'))
    monkeypatch.setattr(config, 'isolate_feature', None)
    plain = saliency_settings(32, 'logit', 1)
    assert 'isolate_feature' not in plain
    json.dump(plain, open(saliency_meta_path(str(cache)), 'w'))
    check_saliency_cache(str(cache))
    check_saliency_cache(str(cache), plain)
    monkeypatch.setattr(config, 'isolate_feature', 7)
    iso = saliency_settings(32, 'logit', 1)
    assert iso['isolate_feature'] == 7
    for expected in (None, iso):                    # a whole-model map is refused when isolating
        with pytest.raises(RuntimeError, match='isolate_feature'):
            check_saliency_cache(str(cache), expected)
    json.dump(iso, open(saliency_meta_path(str(cache)), 'w'))
    check_saliency_cache(str(cache), iso)
    monkeypatch.setattr(config, 'isolate_feature', None)
    for expected in (None, saliency_settings(32, 'logit', 1)):   # and an isolated map otherwise
        with pytest.raises(RuntimeError, match='isolate_feature'):
            check_saliency_cache(str(cache), expected)


def test_rank1_isolates_each_images_own_rank1_feature(setup, monkeypatch):
    configs, x, model, mean, std = setup
    monkeypatch.setattr(config, 'isolate_feature', 'rank1')
    generator = SaliencyMapGenerator(model, None, configs, torch.device('cpu'), mean, std,
                                     attribution_mode='logit', eg_samples=1, n_steps=64)
    generator.baseline_pool = x[2:3]
    w = generator.wrapped_mlp
    chosen = set()
    for row in range(2):
        with torch.no_grad():
            own = w.standardised_features(x[row:row + 1])
            target = int(model(own).argmax())
        expected = generator.rank_activation_features(own, target, [1])[0]
        generator._set_multiclass_targets(x[row:row + 1], [target])
        assert w.isolation_index == expected
        chosen.add(expected)
        # gradient only in that feature's matrix
        point = (0.5 * (x[row:row + 1] + x[2:3])).requires_grad_(True)
        w(point)[0, target].backward()
        _, inside = _config_of(configs, expected)
        outside = torch.ones_like(point.grad[0], dtype=torch.bool)
        outside[inside] = False
        assert (point.grad[0][outside] == 0).all() and point.grad[0][inside].abs().sum() > 0
        record = generator.compute_completeness([_images()[row]], [target])[0]
        with torch.no_grad():
            ref = w.standardised_features(x[2:3])
            moved = own.clone()
            moved[0, expected] = ref[0, expected]
            reference = (model(own)[0, target] - model(moved)[0, target]).item()
        assert record['reference'] == pytest.approx(reference, rel=1e-4, abs=1e-5)
    maps = generator.generate_saliency_maps(np.asarray(_images()[:2]), [0, 1], batch_size=1)
    assert maps.shape == (2, WIDTH, WIDTH) and np.isfinite(maps).all()
    with pytest.raises(ValueError, match='one image'):
        generator.generate_saliency_maps(np.asarray(_images()[:2]), [0, 1], batch_size=2)


def test_srfamap_metrics_with_rank1_isolation(setup, monkeypatch):
    """2026-11-17: the isolated maps get the SRFAMap metrics, RIS included. Faithfulness Estimate
    reads the plain model (ExplanationWrapper, no isolation); RIS re-explains each perturbed
    image through its own rank-1 feature, like the stored map."""
    from radiomics_saliency.models import ExplanationWrapper
    from radiomics_saliency.steps.metrics import saliency_explainer
    configs, x, model, mean, std = setup
    monkeypatch.setattr(config, 'isolate_feature', 'rank1')
    generator = SaliencyMapGenerator(model, ExplanationWrapper(model, configs, mean, std), configs,
                                     torch.device('cpu'), mean, std, attribution_mode='logit',
                                     eg_samples=1, n_steps=16)
    generator.baseline_pool = x[2:3]
    images = np.asarray(_images()[:2])
    targets = np.asarray([[0], [1]])
    maps = generator.generate_saliency_maps(images, [0, 1], batch_size=1)
    explained = []
    explain = saliency_explainer(generator)

    def recording(model, inputs, targets):
        out = explain(model, inputs, targets)
        explained.append(generator.wrapped_mlp.isolation_index)
        return out
    m = generator.compute_map_metrics(images, maps, targets, recording)
    assert explained and all(i is not None for i in explained)       # RIS re-explained, isolated
    for key in ('faithfulnessEstimate', 'sparseness', 'relativeInputStability'):
        assert len(m[key]) == 2 and all(v is not None for v in m[key]), (key, m[key])
    # RIS itself is not required finite: when the noise changes an image's rank-1 feature, the
    # re-explanation is another feature's map and the ratio can be huge (14979 on this toy).


def test_rank1_needs_an_index_and_is_stamped(monkeypatch, setup):
    monkeypatch.setattr(config, 'isolate_feature', 'rank1')
    configs, x, model, mean, std = setup
    w = RadiomicsMLPExplanationWrapper(model, configs, mean, std)
    with pytest.raises(ValueError, match='rank1'):
        w.set_isolation_context(x[0:1])
    assert saliency_settings(32, 'logit', 1)['isolate_feature'] == 'rank1'
