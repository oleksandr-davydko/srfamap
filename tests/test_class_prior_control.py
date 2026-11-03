"""'class-prior': the class-conditional null control of KAR/ROAR (2026-10-16). Random tissue
pixels, the same count as 'postop', drawn from the predicted class's average 'postop' mask
over the training images -- it knows the class, as the SRFAMap does, but not the image."""
import numpy as np
import pytest

from radiomics_saliency.engines import selection


def _maps():
    # Two classes with disjoint positive regions: class 0 lights up the left half, class 1
    # the right half; every image is tissue everywhere.
    rng = np.random.default_rng(0)
    maps = np.zeros((6, 8, 8))
    for i in range(6):
        half = slice(0, 4) if i < 3 else slice(4, 8)
        maps[i][:, half] = rng.uniform(0.1, 1.0, (8, 4))
    return maps, np.array([0, 0, 0, 1, 1, 1])


def test_prior_is_the_average_postop_mask_per_class():
    maps, labels = _maps()
    priors = selection.class_prior_maps(maps, labels, percentile=50)
    assert sorted(priors) == [0, 1]
    expected = np.mean([selection._saliency_selection_mask(m, 50, 'postop') for m in maps[:3]], axis=0)
    np.testing.assert_allclose(priors[0], expected)
    assert priors[0][:, 4:].sum() == 0 and priors[1][:, :4].sum() == 0


def test_draw_matches_postop_count_and_stays_inside_the_class_prior():
    maps, labels = _maps()
    priors = selection.class_prior_maps(maps, labels, percentile=50)
    image = np.ones((8, 8))
    for i, c in enumerate(labels):
        chosen = selection._saliency_selection_mask(maps[i], 50, 'class-prior', image=image,
                                                    rng=np.random.default_rng([0, i]), prior=priors[c])
        postop = selection._saliency_selection_mask(maps[i], 50, 'postop')
        assert chosen.sum() == postop.sum()
        outside = chosen[:, 4:] if c == 0 else chosen[:, :4]
        assert outside.sum() == 0


def test_draw_never_leaves_tissue_and_fills_up_past_the_prior_support():
    maps, labels = _maps()
    prior = np.zeros((8, 8), dtype='float32')
    prior[0, 0] = 1.0                       # support of one pixel, far fewer than the count
    image = np.ones((8, 8))
    image[7] = 0                            # background row
    chosen = selection._saliency_selection_mask(maps[0], 0, 'class-prior', image=image,
                                                rng=np.random.default_rng(1), prior=prior)
    assert chosen[0, 0]
    assert chosen.sum() == min(int((maps[0] > 0).sum()), int(image.sum()))
    assert not chosen[7].any()


def test_reproducible_from_the_seed_and_needs_a_prior():
    maps, labels = _maps()
    priors = selection.class_prior_maps(maps, labels, percentile=70)
    images = np.ones((6, 8, 8))
    per_image = [priors[c] for c in labels]
    a = selection.build_high_saliency_exclusion_masks(images, maps, 70, 'class-prior', invert=True, seed=3, priors=per_image)
    b = selection.build_high_saliency_exclusion_masks(images, maps, 70, 'class-prior', invert=True, seed=3, priors=per_image)
    np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError):
        selection._saliency_selection_mask(maps[0], 70, 'class-prior', image=images[0], rng=np.random.default_rng(0))


def test_pipeline_queues_the_extra_kar_conditions_first():
    import importlib.util, os
    spec = importlib.util.spec_from_file_location(
        'pipeline', os.path.join(os.path.dirname(__file__), '..', 'scripts', 'pipeline.py'))
    pipeline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pipeline)
    ds = {'name': 'x', 'dn': 'x', 'out': '/tmp/x', 'stages': ['main'], 'splits': [0],
          'sal_kar_extra': ['class-prior'], 'variants': [{'tag': 'rs_bw1_r3', 'args': ''}]}
    conds = [j for j in pipeline.build_jobs(ds, {}) if j.kind == 'cond']
    assert [j.name for j in conds[:5]] == [f'keep_class-prior_p{p}' for p in (10, 30, 50, 70, 90)]
    assert '--roar-invert' in conds[0].args and 'class-prior' in conds[0].args
    assert not any(j.name.startswith('retrained_class-prior') for j in conds)
