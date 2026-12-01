"""Shortcut sanity test dataset: class glyphs stamped into the liver_masked tissue."""
import numpy as np
import pytest

from data import datasets


def _masked_images(n=40, seed=3):
    rng = np.random.default_rng(seed)
    images = rng.integers(1, 204, (n, 64, 64)).astype(np.uint8)
    images[:, :, :20] = 0                     # background outside the tissue
    images[:, 30:34, 40:44] = 0               # a hole inside it
    labels = (np.arange(n) % 2).reshape(-1, 1)
    return images, labels


@pytest.mark.parametrize('glyph', ['4', '7', '10', '10thick', '16'])
def test_glyphs_differ_only_in_shape(glyph):
    g0, g1 = datasets.SHORTCUT_GLYPHS[glyph][0], datasets.SHORTCUT_GLYPHS[glyph][1]
    assert g0.shape == g1.shape and g0.shape[0] == g0.shape[1]
    assert g0.sum() == g1.sum()
    for g in (g0, g1):                        # both fill the whole box
        assert g.any(0).all() and g.any(1).all()
    assert (g0 != g1).any()


@pytest.mark.parametrize('glyph', ['4', '7', '10', '10thick', '16'])
def test_each_image_gets_its_class_glyph_on_tissue_only(glyph):
    size = datasets.SHORTCUT_GLYPHS[glyph][0].shape[0]
    images, labels = _masked_images()
    stamped, corners = datasets.plant_shortcut(images, labels, glyph=glyph)
    for img, src, lab, (r, c) in zip(stamped, images, labels.ravel(), corners):
        window = src[r:r + size, c:c + size]
        assert window.shape == (size, size) and (window > 0).all()
        g = datasets.SHORTCUT_GLYPHS[glyph][int(lab)]
        np.testing.assert_array_equal(img[r:r + size, c:c + size] == datasets.SHORTCUT_VALUE, g)
        np.testing.assert_array_equal(img[r:r + size, c:c + size][~g], window[~g])
        outside = np.ones_like(img, dtype=bool)
        outside[r:r + size, c:c + size] = False
        np.testing.assert_array_equal(img[outside], src[outside])
    assert len({tuple(x) for x in corners}) > 1                   # positions vary
    np.testing.assert_array_equal(images, _masked_images()[0])   # input untouched


@pytest.mark.parametrize('glyph', ['4', '7', '10', '10thick', '16'])
def test_planting_is_deterministic(glyph):
    images, labels = _masked_images()
    a, ca = datasets.plant_shortcut(images, labels, glyph=glyph)
    b, cb = datasets.plant_shortcut(images, labels, glyph=glyph)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(ca, cb)


def test_marks_plant_one_glyph_on_one_class_only():
    """'liver_fatty_masked_shortcut16fatty1': "1" on label 1, label 0 unmarked, same windows."""
    images, labels = _masked_images()
    both, corners = datasets.plant_shortcut(images, labels, glyph='16')
    fatty1, corners1 = datasets.plant_shortcut(images, labels, glyph='16', marks={1: 0})
    np.testing.assert_array_equal(corners, corners1)
    y = labels.ravel()
    np.testing.assert_array_equal(fatty1[y == 0], images[y == 0])
    for img, (r, c) in zip(fatty1[y == 1], corners1[y == 1]):
        np.testing.assert_array_equal(img[r:r + 16, c:c + 16] == datasets.SHORTCUT_VALUE,
                                      datasets.SHORTCUT_GLYPHS['16'][0])
    assert datasets.SHORTCUT_DATASETS['liver_fatty_masked_shortcut16fatty1'] == ('16', {1: 0})


def test_outside_glyph_stays_clear_of_the_tissue():
    """'liver_fatty_masked_shortcut16fatty1out': glyph on background, SHORTCUT_GAP from tissue."""
    images, labels = _masked_images()
    images[:, :, :44] = 0                     # room for a 16-wide window plus the gap
    stamped, corners = datasets.plant_shortcut(images, labels, glyph='16', marks={1: 0}, outside=True)
    y, gap = labels.ravel(), datasets.SHORTCUT_GAP
    np.testing.assert_array_equal(stamped[y == 0], images[y == 0])
    for src, img, (r, c) in zip(images[y == 1], stamped[y == 1], corners[y == 1]):
        assert not src[max(r - gap, 0):r + 16 + gap, max(c - gap, 0):c + 16 + gap].any()
        np.testing.assert_array_equal(img[r:r + 16, c:c + 16] == datasets.SHORTCUT_VALUE,
                                      datasets.SHORTCUT_GLYPHS['16'][0])
        assert (img == datasets.SHORTCUT_VALUE).sum() == datasets.SHORTCUT_GLYPHS['16'][0].sum()
    assert len({tuple(x) for x in corners}) > 1
    assert 'liver_fatty_masked_shortcut16fatty1out' in datasets.SHORTCUT_OUTSIDE
