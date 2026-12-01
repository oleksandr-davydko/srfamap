"""experiments/common/occlusion_agreement.py: reading patch drops back from occlusion maps, and its metrics."""
import math

import numpy as np
import pytest

from radiomics_saliency.engines.occlusion import patch_positions

from experiments.common import occlusion_agreement as agreement  # noqa: E402


def occlusion_map(image, drops, patch=7):
    """What OcclusionExplainer._map writes for {(y, x): drop}."""
    total, count = np.zeros(image.shape), np.zeros(image.shape)
    for (y, x), d in drops.items():
        total[y:y + patch, x:x + patch] += d
        count[y:y + patch, x:x + patch] += 1
    result = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    result[image <= 0] = 0.0
    return result.astype('float32')


def all_drops(image, rng, patch=7):
    tissue = image > 0
    return {(y, x): float(rng.normal() or 1.0)
            for y in patch_positions(image.shape[0], patch, patch)
            for x in patch_positions(image.shape[1], patch, patch)
            if tissue[y:y + patch, x:x + patch].any()}


@pytest.mark.parametrize('size', [64, 256, 21, 7, 5])
def test_patch_positions_equal_the_engine(size):
    assert agreement.patch_positions(size, min(7, size), min(7, size)) == patch_positions(size, min(7, size), min(7, size))


@pytest.mark.parametrize('size', [64, 256])
def test_every_drop_is_read_back_exactly_including_the_flush_edge_patches(size):
    rng = np.random.default_rng(0)
    image = np.ones((size, size))
    drops = all_drops(image, rng)
    occ = occlusion_map(image, drops)[None]
    read, attribution, tissue_px, sd = agreement.patch_tables(occ, np.ones_like(occ), 7, 7)
    starts = patch_positions(size, 7, 7)
    expected = np.array([drops[(y, x)] for y in starts for x in starts], dtype='float32')
    assert np.allclose(read[0], expected, atol=1e-6)
    assert sd < 1e-5
    assert (attribution[0] == 49).all() and (tissue_px[0] == 49).all()


def test_background_patches_are_left_out_and_edge_patches_are_marked_partial():
    rng = np.random.default_rng(1)
    image = np.zeros((64, 64))
    image[10:40, 12:50] = 1
    drops = all_drops(image, rng)
    occ = occlusion_map(image, drops)[None]
    sal = (image * rng.normal(size=image.shape)).astype('float32')[None]
    drop, attribution, tissue_px, _ = agreement.patch_tables(occ, sal, 7, 7)
    starts = patch_positions(64, 7, 7)
    index = {(y, x): i for i, (y, x) in enumerate((y, x) for y in starts for x in starts)}
    assert (~np.isnan(drop[0])).sum() == len(drops)
    assert all(math.isclose(drop[0][index[k]], v, abs_tol=1e-6) for k, v in drops.items())
    assert np.isnan(drop[0][index[(0, 0)]]) and tissue_px[0][index[(0, 0)]] == 0
    y, x = 7, 7
    assert tissue_px[0][index[(y, x)]] == (image[y:y + 7, x:x + 7] > 0).sum()
    assert math.isclose(attribution[0][index[(14, 14)]], float(sal[0, 14:21, 14:21].astype('float64').sum()), abs_tol=1e-9)


def test_a_flush_patch_whose_exclusive_pixels_have_no_tissue_is_unreadable():
    image = np.zeros((64, 64))
    image[:, :60] = 1                     # columns 57-59 are tissue, the flush patch's own column 63 is not
    occ = occlusion_map(image, all_drops(image, np.random.default_rng(2)))[None]
    drop, *_ = agreement.patch_tables(occ, image[None].astype('float32'), 7, 7)
    assert np.isnan(drop[0].reshape(10, 10)[:, 9]).all()
    assert not np.isnan(drop[0].reshape(10, 10)[:, 8]).any()


def test_metrics_for_perfect_reversed_and_chance_values():
    d = np.arange(1., 21.) - 10.5
    full = np.full(20, 49.)
    same = agreement.image_metrics(d, d * 3, full, 7)
    assert math.isclose(same['pearson'], 1) and math.isclose(same['spearman'], 1) and same['n_patches'] == 20
    assert same['top1_hit'] == 1 and same['top10_overlap'] == 1 and same['sign_agreement'] == 1
    assert same['top1_chance'] == 1 / 20 and same['top10_chance'] == 2 / 20
    assert math.isclose(same['sign_chance'], 0.5)
    flipped = agreement.image_metrics(d, -d, full, 7)
    assert math.isclose(flipped['pearson'], -1) and flipped['top1_hit'] == 0
    assert flipped['top10_overlap'] == 0 and flipped['sign_agreement'] == 0


def test_pearson_full_ignores_partial_patches_and_the_control_uses_shared_patches():
    d = np.array([1., 2., 3., 4., 100., math.nan])
    a = np.array([4., 3., 2., 1., 100., 5.])
    tissue = np.array([49., 49., 49., 49., 3., 49.])
    other = np.array([1., math.nan, 3., 2., 5., 9.])
    m = agreement.image_metrics(d, a, tissue, 7, other)
    assert m['n_patches'] == 5 and m['pearson'] > 0.9
    assert math.isclose(m['pearson_full'], -1)
    assert math.isclose(m['pearson_mismatched'], np.corrcoef(a[[0, 2, 3, 4]], other[[0, 2, 3, 4]])[0, 1])


def test_ranks_average_ties():
    assert agreement.ranks(np.array([10., 20., 20., 30.])).tolist() == [1, 2.5, 2.5, 4]


def test_summary_weights_splits_equally_and_counts_images():
    def row(split, value):
        return {'dataset': 'x', 'split': split, 'n_patches': 10, **dict.fromkeys(agreement.METRICS, value)}
    rows = [row(0, 0.0), row(0, 0.0), row(0, 0.0), row(1, 1.0), row(1, math.nan)]
    line = agreement.summarise(rows)[0]
    assert line['n_splits'] == 2 and line['n_images'] == 5
    assert line['pearson_mean'] == 0.5 and math.isclose(line['pearson_sd'], math.sqrt(0.5))
    assert line['pearson_images'] == 4


def test_settings_refuse_maps_of_different_targets(tmp_path):
    import json
    (tmp_path / 'test_occlusion_raw_meta.json').write_text(json.dumps({'target': 'pairwise logit margin', 'patch': 7, 'stride': 7}))
    (tmp_path / 'test_saliency_raw_meta.json').write_text(json.dumps({'attribution_mode': 'logit'}))
    with pytest.raises(ValueError):
        agreement.read_settings(str(tmp_path), str(tmp_path))
