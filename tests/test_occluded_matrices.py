"""Incremental occluded texture matrices (radiomics_rs/src/occlusion.rs) == full recomputation.

Every radiomics_rs.occluded_<method>(image, boxes) row must equal <method>(image, mask=box):
the matrix of the image with that box excluded, computed from scratch. The images are
chosen to stress what the incremental update must get right -- runs and zones much longer
than the patch (constant images, stripes, few-level noise, checkerboards whose diagonal
zone spans the image, a ring a patch cuts in two), background with omit_zeros, patches on
edges and corners, patches as large as the image, non-square images and boxes.

Counts are compared exactly. NGTDM's s_i is a real-valued sum accumulated in another
order, so it is compared to f32 precision.
"""
import itertools

import numpy as np
import pytest

r = pytest.importorskip('radiomics_rs')
if not hasattr(r, 'occluded_glcm'):
    pytest.skip('radiomics_rs built without occluded_* (rebuild: maturin develop --release)',
                allow_module_level=True)


# --- images -----------------------------------------------------------------------------

def _smooth(rng, shape, levels):
    """Spatially correlated texture with grey levels 1..levels."""
    noise = rng.normal(size=shape)
    for _ in range(3):
        noise = (noise + np.roll(noise, 1, 0) + np.roll(noise, -1, 0) + np.roll(noise, 1, 1) + np.roll(noise, -1, 1)) / 5
    ranks = noise.ravel().argsort().argsort().reshape(shape)
    return (1 + ranks * levels // ranks.size).astype(np.uint8)


def _images():
    rng = np.random.default_rng(12345)
    out = {}
    out['constant'] = np.full((20, 20), 7, np.uint8)                       # one zone, full-row runs
    out['few_levels_noise'] = rng.integers(1, 4, (24, 24)).astype(np.uint8)
    out['many_levels_noise'] = rng.integers(1, 256, (24, 24)).astype(np.uint8)
    out['smooth_8_levels'] = _smooth(rng, (24, 24), 8)
    out['smooth_255_levels'] = _smooth(rng, (32, 32), 255)
    h = np.ones((20, 20), np.uint8)
    h[::2] = 2
    out['horizontal_stripes'] = h
    out['vertical_stripes'] = np.ascontiguousarray(h.T)
    out['checkerboard'] = (1 + (np.add.outer(np.arange(20), np.arange(20)) % 2)).astype(np.uint8)
    ring = np.full((21, 21), 3, np.uint8)
    yy, xx = np.mgrid[:21, :21]
    ring[(np.abs(np.hypot(yy - 10, xx - 10) - 7) < 1.0)] = 9               # one thin ring-shaped zone
    out['ring'] = ring
    blob = np.zeros((24, 24), np.uint8)                                    # tissue on background
    by, bx = np.mgrid[:24, :24]
    blob[(by - 11) ** 2 + (bx - 13) ** 2 < 81] = 1
    blob[blob > 0] = rng.integers(1, 5, int((blob > 0).sum()))
    out['blob_on_background'] = blob
    with_zeros = rng.integers(0, 3, (20, 20)).astype(np.uint8)            # zeros scattered inside
    out['scattered_zeros'] = with_zeros
    out['non_square'] = _smooth(rng, (17, 29), 4)
    out['single_row'] = rng.integers(1, 3, (1, 25)).astype(np.uint8)
    out['single_column'] = rng.integers(1, 3, (25, 1)).astype(np.uint8)
    return out


IMAGES = _images()


def _boxes(shape):
    """Squares of several sizes on a grid (stride 2 for 1-2 px, 3 otherwise), always
    flush with every edge, plus thin and full-image boxes; inclusive (r0, r1, c0, c1)."""
    rows, cols = shape
    boxes = set()
    for p in (1, 2, 3, 7):
        ph, pw = min(p, rows), min(p, cols)
        step = 2 if p <= 2 else 3
        ys = sorted(set(range(0, rows - ph + 1, step)) | {rows - ph})
        xs = sorted(set(range(0, cols - pw + 1, step)) | {cols - pw})
        boxes.update((y, y + ph - 1, x, x + pw - 1) for y in ys for x in xs)
    boxes.add((0, rows - 1, 0, cols - 1))                                  # everything occluded
    boxes.add((0, rows - 1, cols // 2, cols // 2))                          # a full-height column
    boxes.add((rows // 2, rows // 2, 0, cols - 1))                          # a full-width row
    boxes.add((0, min(1, rows - 1), 0, min(4, cols - 1)))                   # thin, in a corner
    return np.array(sorted(boxes), dtype=np.int64)


def _mask(shape, box):
    m = np.zeros(shape, np.uint8)
    r0, r1, c0, c1 = box
    m[r0:r1 + 1, c0:c1 + 1] = 1
    return m


# --- configurations ---------------------------------------------------------------------

def _configs(shape):
    """(name, occluded(image, boxes, threads), full(image, mask)) for every parameter the
    classifier uses and more: all four GLCM angles, distances 1-3, GLDM alpha 0-2 and delta
    1-5, NGTDM delta 1-3, GLSZM with clipped (small) and unclipped widths."""
    out = []
    for omit in (True, False):
        for angle, distance in itertools.product((0, 45, 90, 135), (1, 2, 3)):
            out.append((f'glcm_a{angle}_d{distance}_o{omit}',
                        lambda im, b, t, a=angle, d=distance, o=omit: r.occluded_glcm(im, b, a, d, o, threads=t),
                        lambda im, m, a=angle, d=distance, o=omit: r.glcm(im, a, d, o, mask=m)))
        out.append((f'glrlm_o{omit}', lambda im, b, t, o=omit: r.occluded_glrlm(im, b, o, threads=t),
                    lambda im, m, o=omit: r.glrlm(im, o, mask=m)))
        for width in (3, shape[0] * shape[1]):
            out.append((f'glszm_w{width}_o{omit}',
                        lambda im, b, t, w=width, o=omit: r.occluded_glszm(im, b, o, w, threads=t),
                        lambda im, m, w=width, o=omit: r.glszm(im, o, w, mask=m)))
        for alpha, delta in itertools.product((0, 1, 2), (1, 3, 5)):
            out.append((f'gldm_a{alpha}_d{delta}_o{omit}',
                        lambda im, b, t, a=alpha, d=delta, o=omit: r.occluded_gldm(im, b, a, d, o, threads=t),
                        lambda im, m, a=alpha, d=delta, o=omit: r.gldm(im, a, d, o, mask=m)))
        for delta in (1, 2, 3):
            out.append((f'ngtdm_d{delta}_o{omit}',
                        lambda im, b, t, d=delta, o=omit: r.occluded_ngtdm(im, b, d, o, threads=t),
                        lambda im, m, d=delta, o=omit: r.ngtdm(im, d, o, mask=m)))
    return out


def _assert_equal(name, occluded, full, context):
    full = np.asarray(full, dtype=np.float32)
    assert occluded.shape == full.shape, (context, occluded.shape, full.shape)
    if name.startswith('ngtdm'):
        np.testing.assert_array_equal(occluded[:, :2], full[:, :2], err_msg=f'{context}: n_i / p_i')
        scale = max(1.0, float(np.abs(full[:, 2]).max()))
        np.testing.assert_allclose(occluded[:, 2], full[:, 2], rtol=1e-6, atol=1e-6 * scale,
                                   err_msg=f'{context}: s_i')
    else:
        np.testing.assert_array_equal(occluded, full, err_msg=context)


@pytest.mark.parametrize('image_name', sorted(IMAGES))
def test_occluded_matrices_equal_full_recomputation(image_name):
    image = IMAGES[image_name]
    boxes = _boxes(image.shape)
    for name, occluded_fn, full_fn in _configs(image.shape):
        occluded = occluded_fn(image, boxes, 2)
        assert occluded.dtype == np.float32 and occluded.shape[0] == len(boxes)
        for k, box in enumerate(boxes):
            _assert_equal(name, occluded[k], full_fn(image, _mask(image.shape, box)),
                          f'{image_name} {name} box {tuple(box)}')


def test_long_runs_and_large_zones_are_actually_exercised():
    """Guards the test images: they must contain runs and zones far longer than a 7x7
    patch, which a purely local update would get wrong."""
    image = IMAGES['constant']
    glrlm = r.glrlm(image, True)
    assert glrlm[7, image.shape[1] - 1] == image.shape[0]                  # every row is one run
    assert r.glszm(image, True, image.size)[7, image.size - 1] == 1         # one zone of every pixel
    board = IMAGES['checkerboard']
    assert r.glszm(board, True, board.size)[:, board.size // 2 - 1].sum() == 2   # two diagonal zones
    # a box through the middle of the constant image splits its zone in two and every
    # run it crosses in two
    box = np.array([[0, image.shape[0] - 1, 9, 10]], dtype=np.int64)
    split = r.occluded_glszm(image, box, True, image.size)[0]
    assert split[7, 9 * image.shape[0] - 1] == 2 and split[7].sum() == 2  # two 9 x 20 zones
    runs = r.occluded_glrlm(image, box, True)[0]
    assert runs[7, 8] == 2 * image.shape[0] and runs[7].sum() == 2 * image.shape[0]  # 9 + 9 per row


def test_ring_zone_cut_by_a_patch_becomes_one_arc_or_two_pieces():
    ring = IMAGES['ring']
    width = ring.size
    whole = r.glszm(ring, True, width)
    assert whole[9].sum() == 1                                             # the ring is one zone
    # cut through the ring at the top and the bottom: two arcs
    boxes = np.array([[0, 5, 9, 11], [15, 20, 9, 11]], dtype=np.int64)
    m = np.maximum(_mask(ring.shape, boxes[0]), _mask(ring.shape, boxes[1]))
    assert r.glszm(ring, True, width, mask=m)[9].sum() == 2
    # one cut leaves one arc: same count, smaller size, and it matches the full computation
    one = r.occluded_glszm(ring, boxes[:1], True, width)[0]
    assert one[9].sum() == 1
    np.testing.assert_array_equal(one, r.glszm(ring, True, width, mask=_mask(ring.shape, boxes[0])))


def test_thread_count_does_not_change_the_result():
    image = IMAGES['smooth_8_levels']
    boxes = _boxes(image.shape)
    for name, occluded_fn, _ in _configs(image.shape):
        np.testing.assert_array_equal(occluded_fn(image, boxes, 1), occluded_fn(image, boxes, 4), err_msg=name)
        np.testing.assert_array_equal(occluded_fn(image, boxes, 1), occluded_fn(image, boxes, 0), err_msg=name)


def test_no_boxes_gives_an_empty_batch():
    image = IMAGES['few_levels_noise']
    empty = np.zeros((0, 4), dtype=np.int64)
    assert r.occluded_glcm(image, empty, 0, 1, True).shape == (0, 256, 256)
    assert r.occluded_glrlm(image, empty, True).shape == (0, 256, image.shape[1])
    assert r.occluded_glszm(image, empty, True, 5).shape == (0, 256, 5)
    assert r.occluded_gldm(image, empty, 1, 3, True).shape == (0, 256, 256)
    assert r.occluded_ngtdm(image, empty, 1, True).shape == (0, 256, 3)


@pytest.mark.parametrize('box', [(-1, 2, 0, 2), (0, 2, 0, 24), (0, 24, 0, 2), (3, 2, 0, 2), (0, 2, 5, 4)])
def test_boxes_outside_the_image_or_empty_are_refused(box):
    image = IMAGES['few_levels_noise']                                    # 24 x 24
    with pytest.raises(ValueError):
        r.occluded_glcm(image, np.array([box], dtype=np.int64), 0, 1, True)


def test_glszm_needs_a_fixed_width_and_boxes_need_four_columns():
    image = IMAGES['few_levels_noise']
    with pytest.raises(ValueError):
        r.occluded_glszm(image, np.array([[0, 1, 0, 1]], dtype=np.int64), True, 0)
    with pytest.raises(ValueError):
        r.occluded_glrlm(image, np.array([[0, 1, 0]], dtype=np.int64), True)


# --- the Python wrapper: the classifier's own configuration --------------------------------

def test_wrapper_equals_get_texture_matrices_with_the_box_masked(monkeypatch):
    from radiomics_saliency import config
    from radiomics_saliency.feature_extraction import get_occluded_texture_matrices, get_texture_matrices
    from radiomics_saliency.steps.features import build_extraction_parameters
    monkeypatch.setattr(config, 'image_max_width', 32)
    monkeypatch.setattr(config, 'glszm_max_size', 0)
    configs = build_extraction_parameters(32)
    image = IMAGES['smooth_255_levels']
    boxes = np.array([(y, y + 6, x, x + 6) for y in (0, 7, 14, 21, 25) for x in (0, 7, 14, 21, 25)], dtype=np.int64)
    batch = get_occluded_texture_matrices(image, configs, boxes, threads=2)
    assert len(batch) == len(configs)
    for k, box in enumerate(boxes):
        full = get_texture_matrices(image, configs, mask=_mask(image.shape, box))
        for (method, _), occluded, expected in zip(configs, batch, full):
            _assert_equal(method, occluded[k], expected, f'{method} box {tuple(box)}')
