"""experiments/diagnostics/occlusion_pixel_correlation.py: per-image correlation of the two maps over tissue pixels."""
import math

import numpy as np

from experiments.diagnostics import occlusion_pixel_correlation as pixel


def maps(seed=0):
    rng = np.random.default_rng(seed)
    occ = rng.normal(size=(16, 16)).astype('float32')
    occ[:8] = 0
    return occ


def test_background_is_left_out_and_identical_maps_correlate_fully():
    occ = maps()
    m = pixel.image_metrics(occ, occ * 2)
    assert m['n_patches'] == 128
    assert math.isclose(m['pearson'], 1) and math.isclose(m['spearman'], 1) and m['sign_agreement'] == 1


def test_reversed_maps_and_the_sign_chance():
    occ = maps(1)
    m = pixel.image_metrics(occ, -occ)
    assert math.isclose(m['pearson'], -1) and m['sign_agreement'] == 0
    p = float((occ[occ != 0] > 0).mean())
    assert math.isclose(m['sign_chance'], 2 * p * (1 - p))


def test_the_background_would_inflate_the_correlation_if_it_were_counted():
    rng = np.random.default_rng(2)
    occ, sal = np.zeros((16, 16)), np.zeros((16, 16))
    occ[8:], sal[8:] = 5 + rng.normal(size=(8, 16)), 5 + rng.normal(size=(8, 16))
    assert abs(pixel.image_metrics(occ, sal)['pearson']) < 0.3 < np.corrcoef(occ.ravel(), sal.ravel())[0, 1]


def test_the_control_uses_pixels_that_are_tissue_in_both_images():
    occ, other = maps(3), maps(4)
    other[8:12] = 0
    sal = maps(5)
    both = (occ != 0) & (other != 0)
    m = pixel.image_metrics(occ, sal, other)
    assert math.isclose(m['pearson_mismatched'], np.corrcoef(sal[both].astype('float64'), other[both].astype('float64'))[0, 1])


def test_an_empty_image_gives_no_metrics():
    m = pixel.image_metrics(np.zeros((4, 4)), np.zeros((4, 4)))
    assert m['n_patches'] == 0 and math.isnan(m['pearson'])


def test_patch_sums_fill_each_patch_with_its_sum_and_leave_background_at_zero():
    sal = np.zeros((1, 14, 14), dtype='float32')
    sal[0, :7, :7] = 1
    sal[0, :7, 7:] = 2
    sal[0, 7:, :7] = -1
    occ = np.where(sal != 0, 0.5, 0).astype('float32')
    out = pixel.patch_sum_maps(occ, sal, 7, 7)[0]
    assert (out[:7, :7] == 49).all() and (out[:7, 7:] == 98).all() and (out[7:, :7] == -49).all()
    assert (out[7:, 7:] == 0).all()


def test_patch_sums_of_a_partial_patch_count_its_tissue_and_stay_on_tissue():
    sal = np.zeros((1, 7, 7), dtype='float32')
    sal[0, :2, :3] = 2
    out = pixel.patch_sum_maps(sal.copy(), sal, 7, 7)[0]
    assert (out[:2, :3] == 12).all() and (out[2:] == 0).all() and (out[:, 3:] == 0).all()


def test_patch_sums_average_the_overlapping_flush_patches_as_the_occlusion_map_does():
    sal = np.ones((1, 8, 8), dtype='float32')     # patches at 0 and 1 on each axis, all sums 49
    out = pixel.patch_sum_maps(sal.copy(), sal, 7, 7)[0]
    assert np.allclose(out, 49)
    sal[0, 0, 0] = 50                             # only the patch at (0, 0) covers this pixel
    out = pixel.patch_sum_maps(sal.copy(), sal, 7, 7)[0]
    assert out[0, 0] == 98 and out[7, 7] == 49 and math.isclose(out[3, 3], (98 + 49 * 3) / 4)
