"""Occlusion maps (engines/occlusion.py, steps/occlusion.py) and their KAR/ROAR wiring."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from radiomics_saliency.engines import occlusion
from radiomics_saliency.steps import occlusion as occlusion_step
from radiomics_saliency.steps import roar_kar_core


def _fake_texture(image, configs, mask=None):
    # One "matrix": the image's total intensity in its left half, the part the fake model
    # reads; pixels under the mask are excluded, as the real extraction excludes them.
    kept = image.astype('float64') * (1 if mask is None else (1 - mask))
    return [np.array([kept[:, :image.shape[1] // 2].sum()], dtype='float32')]


def _fake_occluded(image, configs, boxes, threads=0):
    # The batched counterpart: one (K, 1) "matrix" per configuration, box k masked out.
    masks = []
    for r0, r1, c0, c1 in np.asarray(boxes).reshape(-1, 4):
        m = np.zeros(image.shape, dtype='uint8')
        m[r0:r1 + 1, c0:c1 + 1] = 1
        masks.append(m)
    return [np.stack([_fake_texture(image, configs, mask=m)[0] for m in masks]).reshape(len(masks), -1)]


def _use_fake(monkeypatch, texture=_fake_texture, occluded=_fake_occluded):
    monkeypatch.setattr(occlusion, 'get_texture_matrices', texture)
    monkeypatch.setattr(occlusion, 'get_occluded_texture_matrices', occluded)


class FakeModel(torch.nn.Module):
    def forward(self, x):                 # logits [0, v]: class 1 margin = v
        return torch.cat([torch.zeros_like(x[:, :1]), x[:, :1]], dim=1)


@pytest.fixture
def explainer(monkeypatch):
    _use_fake(monkeypatch)
    with occlusion.OcclusionExplainer(FakeModel(), [], 'cpu', patch=4, stride=2, workers=1) as e:
        yield e


def test_patch_positions_cover_every_pixel():
    for size, patch, stride in [(16, 4, 2), (17, 4, 3), (64, 8, 4), (256, 32, 16)]:
        covered = np.zeros(size, bool)
        for s in occlusion.patch_positions(size, patch, stride):
            covered[s:s + patch] = True
        assert covered.all()
    assert occlusion.default_patch(256) == (32, 16) and occlusion.default_patch(64) == (8, 4)


def test_map_is_positive_where_removal_hurts_and_zero_off_tissue(explainer):
    image = np.zeros((16, 16), dtype='uint8')
    image[:, :] = 10
    image[:, 12:] = 0                                   # background strip
    m = explainer.explain_one(image, predicted=1)
    assert m.shape == image.shape and m.dtype == np.float32
    assert (m[:, :8] > 0).all()                         # the part the model reads
    assert np.allclose(m[:, 12:], 0)                    # background is 0
    assert m[:, :6].mean() > m[:, 8:12].mean()          # far from what the model reads: less


def test_sign_follows_the_predicted_class(explainer):
    image = np.full((16, 16), 10, dtype='uint8')
    for_one = explainer.explain_one(image, predicted=1)
    for_zero = explainer.explain_one(image, predicted=0)
    np.testing.assert_allclose(for_zero, -for_one, atol=1e-5)


def test_flattened_vectors_are_the_vectorizer_input():
    from radiomics_saliency.models import RadiomicMatricesVectorizer
    mats = [np.arange(6, dtype='float64').reshape(2, 3), np.ones((2, 2), dtype='float32')]
    expected = RadiomicMatricesVectorizer([]).transform(mats).numpy().ravel()
    batched = [np.stack([m, 2 * m]) for m in mats]                       # two copies
    vectors = occlusion._flatten(batched)
    assert vectors.dtype == np.float32 and vectors.shape == (2, expected.size)
    np.testing.assert_array_equal(vectors[0], expected)
    np.testing.assert_array_equal(vectors[1], 2 * expected)


def test_explain_matches_explain_one(explainer):
    images = np.stack([np.full((16, 16), v, dtype='uint8') for v in (5, 10, 20)])
    images[1, :, 10:] = 0
    batch = explainer.explain(images, [1, 0, 1])
    for i, label in enumerate([1, 0, 1]):
        np.testing.assert_allclose(batch[i], explainer.explain_one(images[i], label))


def test_patches_without_tissue_are_skipped(explainer, monkeypatch):
    seen = []
    _use_fake(monkeypatch, occluded=lambda image, configs, boxes, threads=0:
              seen.extend(map(tuple, boxes)) or _fake_occluded(image, configs, boxes))
    image = np.zeros((16, 16), dtype='uint8')
    image[:4, :4] = 10
    explainer.explain_one(image, predicted=1)
    # only the patches touching the 4x4 tissue corner (positions 0 and 2 per axis),
    # as inclusive (r0, r1, c0, c1)
    assert sorted(seen) == [(y, y + 3, x, x + 3) for y in (0, 2) for x in (0, 2)]


def test_copies_are_scored_in_batches_in_box_order(monkeypatch):
    _use_fake(monkeypatch)
    image = np.random.default_rng(0).integers(1, 50, (16, 16)).astype('uint8')
    with occlusion.OcclusionExplainer(FakeModel(), [], 'cpu', patch=2, stride=2, workers=1, batch_size=256) as one:
        whole = one.explain_one(image, predicted=1)
    with occlusion.OcclusionExplainer(FakeModel(), [], 'cpu', patch=2, stride=2, workers=1, batch_size=5) as small:
        np.testing.assert_array_equal(small.explain_one(image, predicted=1), whole)
    # and without the context manager
    np.testing.assert_array_equal(
        occlusion.OcclusionExplainer(FakeModel(), [], 'cpu', patch=2, stride=2, workers=1, batch_size=7)
        .explain_one(image, predicted=1), whole)


def test_step_caches_with_settings_and_refuses_other_settings(tmp_path, monkeypatch):
    _use_fake(monkeypatch)
    generator = SimpleNamespace(wrapped_mlp=FakeModel(), feature_configs=[], device='cpu')
    images = np.full((3, 16, 16), 10, dtype='uint8')
    labels = [1, 0, 1]
    maps = occlusion_step.run(images, images[:1], images[:2], labels, labels[:1], labels[:2], generator,
                              str(tmp_path), occlusion_patch=4, occlusion_stride=2, occlusion_workers=1)
    assert {k: v.shape[0] for k, v in maps.items()} == {'train': 3, 'dev': 1, 'test': 2}
    meta = json.load(open(tmp_path / 'maps' / 'test_occlusion_raw_meta.json'))
    assert meta['patch'] == 4 and meta['stride'] == 2
    again = occlusion_step.run(images, images[:1], images[:2], labels, labels[:1], labels[:2], generator,
                               str(tmp_path), occlusion_patch=4, occlusion_stride=2, occlusion_workers=1)
    np.testing.assert_array_equal(again['train'], maps['train'])
    with pytest.raises(RuntimeError):
        occlusion_step.run(images, images[:1], images[:2], labels, labels[:1], labels[:2], generator,
                           str(tmp_path), occlusion_patch=8, occlusion_stride=4, occlusion_workers=1)


def test_condition_directories_are_labelled_occ():
    assert roar_kar_core.output_dir('m', 'postop', 30, True, 'occlusion', 1) == 'm/keep_occ_postop_p30'
    assert roar_kar_core.output_dir('m', 'postop', 30, False, 'saliency', 1) == 'm/retrained_postop_p30'


def _pipeline():
    from experiments.common import pipeline
    return pipeline


def test_pipeline_builds_the_occlusion_arm():
    pipeline = _pipeline()
    ds = {'name': 'x', 'dn': 'x', 'out': '/tmp/x', 'stages': ['main'], 'splits': [0],
          'occlusion': {'patch': 32, 'stride': 16, 'workers': 6},
          'mem': {'maps_occlusion': 1500}, 'variants': [{'tag': 'rs_bw1_r3', 'args': ''}]}
    jobs = pipeline.build_jobs(ds, {})
    maps = [j for j in jobs if j.name == 'maps_occlusion']
    occ = [j for j in jobs if j.kind == 'cond' and j.name.startswith(('keep_occ_', 'retrained_occ_'))]
    assert len(maps) == 1 and maps[0].after == ('base',) and maps[0].mem() == 1500
    assert '--occlusion-workers' in maps[0].args and '6' in maps[0].args
    assert len(occ) == 2 * len(pipeline.SAL_STRATEGIES) * 5
    assert all(j.after == ('base', 'maps_occlusion') and 'occlusion' in j.args for j in occ)
    srfamap = [j for j in jobs if j.kind == 'cond' and pipeline.is_srfamap_cond(j.name)]
    assert len(srfamap) == 40 and not any(j.name.startswith(('keep_occ', 'retrained_occ')) for j in srfamap)
    assert not any(j.name == 'maps_occlusion' for j in pipeline.build_jobs(dict(ds, occlusion=None), {}))


class ThreeClassModel(torch.nn.Module):
    # logits [v, 2v, 0.5v] from the one fake matrix value v: class 1 is predicted, class 0 is
    # the runner-up, so the three targets drop by different amounts when tissue is removed
    def forward(self, x):
        v = x[:, :1]
        return torch.cat([v, 2 * v, 0.5 * v], dim=1)


@pytest.mark.parametrize('target', ['pairwise', 'ovr_margin', 'logit'])
def test_occlusion_scores_the_requested_target(monkeypatch, target):
    _use_fake(monkeypatch)
    image = np.full((8, 8), 10, dtype='uint8')
    with occlusion.OcclusionExplainer(ThreeClassModel(), [], 'cpu', patch=8, stride=8, workers=1,
                                      target=target) as e:
        value = e.explain_one(image, predicted=1)[0, 0]
    def score(v):
        logits = np.array([v, 2 * v, 0.5 * v])
        return {'pairwise': logits[1] - logits[0], 'logit': logits[1],
                'ovr_margin': logits[1] - np.log(np.exp(logits[[0, 2]]).sum())}[target]
    # the one patch removes the whole left half (v = its intensity), leaving v = 0
    assert value == pytest.approx(score(10.0 * 8 * 4) - score(0.0), rel=1e-5)


def test_occlusion_target_is_recorded_and_pairwise_keeps_the_old_wording(tmp_path, monkeypatch):
    assert occlusion.occlusion_settings(7, 7)['target'] == 'pairwise logit margin'
    _use_fake(monkeypatch)
    images = np.full((2, 16, 16), 10, dtype='uint8')
    generator = SimpleNamespace(wrapped_mlp=FakeModel(), feature_configs=[], device='cpu', attribution_mode='logit')
    occlusion_step.run(images, images[:1], images[:1], [1, 1], [1], [1], generator, str(tmp_path),
                       occlusion_patch=4, occlusion_stride=4, occlusion_workers=1)
    assert json.load(open(tmp_path / 'maps' / 'test_occlusion_raw_meta.json'))['target'] == 'predicted-class logit'
    # a pairwise run must not silently reuse the max-logit cache
    with pytest.raises(RuntimeError):
        occlusion_step.run(images, images[:1], images[:1], [1, 1], [1], [1],
                           SimpleNamespace(wrapped_mlp=FakeModel(), feature_configs=[], device='cpu'),
                           str(tmp_path), occlusion_patch=4, occlusion_stride=4, occlusion_workers=1)


def test_pipeline_occlusion_arm_can_be_kar_only():
    from experiments.common import pipeline
    ds = {'name': 'x', 'dn': 'x', 'out': '/tmp/x', 'stages': ['main'], 'splits': [0],
          'occlusion': {'patch': 7, 'stride': 7, 'directions': ['KAR'],
                        'strategies': ['postop', 'random-control', 'least-attributed']},
          'variants': [{'tag': 'rs_bw1_r3', 'args': ''}]}
    occ = [j.name for j in pipeline.build_jobs(ds, {}) if j.kind == 'cond' and '_occ_' in j.name]
    assert occ == [f'keep_occ_{s}_p{p}' for s in ('postop', 'random-control', 'least-attributed')
                   for p in pipeline.SHARES]


def test_pipeline_occlusion_arm_can_be_limited_to_some_splits():
    from experiments.common import pipeline
    ds = {'name': 'x', 'dn': 'x', 'out': '/tmp/x', 'stages': ['main'], 'splits': [0, 1, 2],
          'occlusion': {'patch': 7, 'stride': 7, 'splits': [0, 2]}, 'variants': [{'tag': 'rs_bw1_r3', 'args': ''}]}
    jobs = pipeline.build_jobs(ds, {})
    assert sorted(j.split for j in jobs if j.name == 'maps_occlusion') == [0, 2]
    assert {j.split for j in jobs if j.kind == 'cond' and '_occ_' in j.name} == {0, 2}


class LinearModel(torch.nn.Module):
    """Two logits from fixed random projections of the raw model input, so every matrix
    cell of every configuration moves the score."""
    def __init__(self, size):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.w = torch.randn(size, 2, generator=g, dtype=torch.float64) / size

    def forward(self, x):
        return (x.double() @ self.w).float()


def test_occlusion_map_with_real_extraction_equals_full_recomputation(monkeypatch):
    """End to end on the classifier's 14 configurations: the incremental occluded matrices
    give the same logits, hence the same map, as recomputing every copy from scratch with
    the patch masked (the extraction before 2026-11-11)."""
    pytest.importorskip('radiomics_rs')
    from radiomics_saliency import config
    from radiomics_saliency.feature_extraction import get_texture_matrices
    from radiomics_saliency.steps.features import build_extraction_parameters
    monkeypatch.setattr(config, 'image_max_width', 24)
    monkeypatch.setattr(config, 'glszm_max_size', 0)
    configs = build_extraction_parameters(24)
    rng = np.random.default_rng(3)
    image = rng.integers(1, 6, (24, 24)).astype('uint8')
    image[:, :5] = 0                                                     # some background
    image[8:16, 8:16] = 4                                                # a zone larger than a patch
    with occlusion.OcclusionExplainer(None, configs, 'cpu', patch=7, stride=7, workers=2, batch_size=4) as e:
        boxes = e.boxes(image)
        size = occlusion._flatten([np.asarray(m)[None] for m in get_texture_matrices(image, configs)]).shape[1]
        e.wrapped_mlp = LinearModel(size)
        logits = e._all_logits(image, boxes)
        new_map = e._map(image, boxes, logits, predicted=1)

        def full(box):
            if box is None:
                return get_texture_matrices(image, configs)
            y, x, p = box
            m = np.zeros(image.shape, dtype='uint8')
            m[y:y + p, x:x + p] = 1
            return get_texture_matrices(image, configs, mask=m)
        reference = np.concatenate([occlusion._flatten([np.asarray(m)[None] for m in full(b)])
                                    for b in [None] + boxes])
        expected = e._logits(reference)
    np.testing.assert_allclose(logits, expected, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(new_map, e._map(image, boxes, expected, predicted=1), rtol=1e-4, atol=1e-6)
