"""Gaussian noise IG reference of experiments/exp3_planted_shortcut/shortcut_reference_maps.py."""
import numpy as np

from experiments.exp3_planted_shortcut.shortcut_reference_maps import noise_image

from data.datasets import SHORTCUT_VALUE


def _images():
    images = np.random.default_rng(1).integers(40, 120, (6, 64, 64)).astype(np.uint8)
    images[:, :, :20] = 0
    return images


def test_noise_follows_the_tissue_and_has_no_background():
    images = _images()
    noise, mean, std = noise_image(images)
    assert noise.shape == images.shape[1:] and noise.dtype == images.dtype
    assert noise.min() >= 1
    tissue = images[:, :, 20:]
    assert abs(mean - tissue.mean()) < 1e-9 and abs(std - tissue.std()) < 1e-9
    assert abs(noise.mean() - mean) < 1.5 and abs(noise.std() - std) < 1.5


def test_a_glyph_does_not_move_the_noise_statistics():
    images = _images()
    marked = images.copy()
    marked[:3, 2:10, 2:10] = SHORTCUT_VALUE          # on background, so tissue is unchanged
    np.testing.assert_array_equal(noise_image(marked)[0], noise_image(images)[0])


def test_noise_depends_only_on_the_seed():
    images = _images()
    np.testing.assert_array_equal(noise_image(images)[0], noise_image(images)[0])
    assert (noise_image(images, 1)[0] != noise_image(images)[0]).any()
