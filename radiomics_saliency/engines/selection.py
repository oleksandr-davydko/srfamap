"""Pixel-selection logic for ROAR/KAR.

Every function here operates on a generic ``(H, W)`` or ``(N, H, W)`` numeric array and a
generic ``(H, W)`` image (for tissue/background detection). None of it references how the
map was produced -- it is equally correct for Integrated-Gradients saliency maps and for
radiomic feature activation maps (RFAM), which is what makes ROAR/KAR explanation-method
agnostic: the caller only needs to point at a compatible ``.npy`` file.

Moved verbatim out of ``radiomics_saliency/saliency.py`` (no behavior change) as part of
splitting that file into an engine layer.
"""
import numpy as np


def _share_count(population_size, percentile):
    """Pixels a share of ``100 - percentile`` keeps out of a population of that size.

    Every count-matched selection derives its size from this one function, so 'postop',
    'random-control' and 'least-attributed' are matched by construction rather than by
    coincidence of two similar expressions.
    """
    return int(round(population_size * (100.0 - percentile) / 100.0))


def _select_top_count(candidate_index, ranking_values, count, shape):
    """Select the ``count`` highest-ranked of ``candidate_index`` deterministically.

    Taking an exact count rather than thresholding at a percentile is what makes the
    selection robust to ties. A percentile threshold combined with ``>=`` sweeps in every
    pixel tied at the threshold, so on a heavily tied map it cannot deliver the requested
    share at all: measured on the liver activation maps, 'postop' returned the entire
    positive set -- 1,313,321 pixels -- at every share from p10 to p90, against the
    134,008 that p10 asks for. On continuous saliency maps the two agree to a Jaccard of
    0.9997 or better, so this changes nothing for attribution maps and fixes activation
    maps. Ties are broken by flat pixel index (``kind='stable'``), which is arbitrary but
    deterministic and therefore reproducible across conditions.
    """
    count = max(0, min(int(count), int(candidate_index.size)))
    if count == 0:
        return np.zeros(shape, dtype=bool)
    order = np.argsort(-ranking_values, kind='stable')[:count]
    selected = np.zeros(int(np.prod(shape)), dtype=bool)
    selected[candidate_index[order]] = True
    return selected.reshape(shape)


def class_prior_maps(maps, predicted_labels, percentile):
    """Per predicted class, the share of training images whose 'postop' selection at this
    share contains each pixel: the class-specific spatial prior of the 'class-prior' control.

    Built from the training images only and applied to train, dev and test alike, by each
    image's predicted class -- the same class the SRFAMap of that image was explained for.
    """
    maps = np.asarray(maps)
    predicted_labels = np.asarray(predicted_labels).reshape(-1)
    priors = {}
    for c in np.unique(predicted_labels):
        members = np.flatnonzero(predicted_labels == c)
        total = np.zeros(maps.shape[1:], dtype='float64')
        for i in members:
            total += _saliency_selection_mask(maps[i], percentile, 'postop')
        priors[int(c)] = (total / len(members)).astype('float32')
    return priors


def _saliency_selection_mask(saliency_map, percentile=90, sign='postop', image=None, rng=None,
                             prior=None):
    """
    Build a boolean mask selecting the most-attributed pixels of a single explanation map.

    Pixels with exactly zero attribution (typically background outside the region of
    interest) never carry attribution, so they are excluded from the ranking; the
    percentile is taken over the non-zero attributions only.

    Only the modes actually used by the methodology (see
    Radiomics-ROAR-Methodology.md section 4) are implemented here. Several earlier
    modes -- 'abs', 'positive', 'negative', 'posplusneg', 'random-nonpositive',
    'random-unattributed', 'positive-minus-top' -- were exploratory, never part of a
    reported result, and have been removed; results already on disk that used them are
    unaffected (this only stops NEW results in those signs from being generated).

    Args:
        saliency_map: Signed attribution map for one image (or an RFAM map, which is
            non-negative for most features -- see the 'random-control'/'postop' notes).
        percentile: Percentile threshold, e.g. 90 selects the top 10% (default: 90)
        sign: Which attributions to rank.
            'postop'   - top share of the positives, ranked among positives only. The
                         primary strategy: count-matched with 'random-control' and
                         'least-attributed' so the three differ only in WHICH pixels.
            'negtop'   - top share of the negatives, ranked among negatives only.
                         Not user-selectable on its own (not in VALID_ROAR_SIGNS) --
                         it exists only because 'both' is built from
                         postop(n) union negtop(n).
            'both'     - union of the top share of positives and the top share of
                         negatives, each ranked within its own sign. NOT count-matched
                         with 'postop' (keeps roughly twice the pixels); reported
                         separately, never as part of the postop/random-control/
                         least-attributed ordering.
            'random-control' - uniformly random pixels drawn from all non-background
                         pixels (intensity > 0), the same COUNT as 'postop' at this
                         share. The ranking plays no part, so it is the baseline an
                         attribution-based selection must beat.
            'least-attributed' - the tissue pixels with the smallest |attribution|,
                         same count as 'postop'. The deterministic bottom of the map's
                         own ranking; see the branch below for detail.
            'class-prior' - a class-conditional null (2026-10-16): random tissue pixels,
                         same count as 'postop', drawn with probability proportional to
                         ``prior`` -- the average 'postop' mask of the image's predicted
                         class over the training set (class_prior_maps). It knows the
                         class, as the SRFAMap does, but nothing about this image.

    Returns:
        Boolean mask with True at the selected pixels
    """
    saliency_map = np.asarray(saliency_map)
    valid = saliency_map != 0
    if not np.any(valid):
        return np.zeros(saliency_map.shape, dtype=bool)

    if sign == 'least-attributed':
        # Deterministic worst case by the map's OWN ranking: the tissue pixels it considers
        # least important, i.e. smallest |attribution|, with the same count as 'postop'.
        # Restricted to non-background so the comparison is like-for-like with 'postop';
        # any zero-attribution tissue pixels sort first. This is the lower anchor of the
        # ordering postop (top of ranking) > random-control (chance) > least-attributed.
        if image is None:
            raise ValueError("sign='least-attributed' needs the image to identify "
                             "background; the mask builders supply it.")
        tissue_index = np.flatnonzero(np.asarray(image) > 0)
        if not tissue_index.size:
            return np.zeros(saliency_map.shape, dtype=bool)
        positive_count = int((valid & (saliency_map > 0)).sum())
        count = _share_count(positive_count, percentile)
        count = max(0, min(count, tissue_index.size))
        if count == 0:
            return np.zeros(saliency_map.shape, dtype=bool)
        magnitudes = np.abs(np.asarray(saliency_map)).reshape(-1)[tissue_index]
        chosen = tissue_index[np.argsort(magnitudes, kind='stable')[:count]]
        selected = np.zeros(saliency_map.size, dtype=bool)
        selected[chosen] = True
        return selected.reshape(saliency_map.shape)

    if sign == 'random-control':
        # Uniformly random draw from the non-background pixels (intensity > 0), sized to
        # match 'postop' at the same share. The map decides only HOW MANY pixels are
        # kept, never WHICH -- so any gap between this and 'postop' is attributable to
        # the attribution ranking rather than to how much was retained.
        if image is None:
            raise ValueError("sign='random-control' needs the image to identify "
                             "background; the mask builders supply it.")
        if rng is None:
            raise ValueError("sign='random-control' needs an rng; the mask builders "
                             "supply one derived from the experiment seed.")
        pool = np.flatnonzero(np.asarray(image) > 0)
        # Size matched to 'postop' at the same share, so the two conditions keep the
        # same NUMBER of pixels and differ only in which ones.
        positive_count = int((valid & (saliency_map > 0)).sum())
        count = _share_count(positive_count, percentile)
        count = max(0, min(count, pool.size))
        if count == 0:
            return np.zeros(saliency_map.shape, dtype=bool)
        chosen = rng.choice(pool, size=count, replace=False)
        selected = np.zeros(saliency_map.size, dtype=bool)
        selected[chosen] = True
        return selected.reshape(saliency_map.shape)

    if sign == 'class-prior':
        if image is None or rng is None or prior is None:
            raise ValueError("sign='class-prior' needs the image, an rng and the class "
                             "prior; the mask builders supply them.")
        pool = np.flatnonzero(np.asarray(image) > 0)
        positive_count = int((valid & (saliency_map > 0)).sum())
        count = max(0, min(_share_count(positive_count, percentile), pool.size))
        if count == 0:
            return np.zeros(saliency_map.shape, dtype=bool)
        # Every tissue pixel keeps a tiny weight, so a draw larger than the prior's support
        # fills up uniformly instead of failing.
        weights = np.asarray(prior, dtype='float64').reshape(-1)[pool] + 1e-9
        chosen = rng.choice(pool, size=count, replace=False, p=weights / weights.sum())
        selected = np.zeros(saliency_map.size, dtype=bool)
        selected[chosen] = True
        return selected.reshape(saliency_map.shape)

    if sign == 'postop':
        # Top share of the POSITIVES, ranked among positives only, taken as an exact
        # count so the selection is tie-proof and matches the controls exactly.
        positive_index = np.flatnonzero(valid & (saliency_map > 0))
        return _select_top_count(
            positive_index, saliency_map.reshape(-1)[positive_index],
            _share_count(positive_index.size, percentile), saliency_map.shape)

    if sign == 'negtop':
        # Top share of the NEGATIVES, ranked among negatives only, by magnitude.
        negative_index = np.flatnonzero(valid & (saliency_map < 0))
        return _select_top_count(
            negative_index, np.abs(saliency_map.reshape(-1)[negative_index]),
            _share_count(negative_index.size, percentile), saliency_map.shape)

    if sign == 'both':
        # Rank positives and negatives independently and keep the union, so each sign
        # contributes the same share OF ITS OWN population. Ranking the two together
        # (as 'abs' does) lets whichever sign carries larger magnitudes crowd the other
        # out entirely; here they cannot compete. Built from the same two selections
        # 'postop' and 'negtop' return, so postop(n) | negtop(n) == both(n) holds by
        # construction rather than by two expressions being kept in step by hand.
        return (_saliency_selection_mask(saliency_map, percentile, 'postop', image, rng)
                | _saliency_selection_mask(saliency_map, percentile, 'negtop', image, rng))

    raise ValueError(
        f"Unknown saliency sign '{sign}'; expected 'postop', 'negtop' (internal, used by "
        f"'both'), 'both', 'random-control', 'least-attributed' or 'class-prior'.")


def remove_high_saliency_pixels(images, saliency_maps, percentile=90, sign='postop', seed=0):
    """
    Remove pixels with highest saliency values from images.

    Args:
        images: Original images array
        saliency_maps: Explanation maps aligned with the given images array
        percentile: Percentile threshold for pixel removal (default: 90 for top 10%)
        sign: 'abs', 'positive' or 'negative'; see _saliency_selection_mask

    Returns:
        Modified images array with high-saliency pixels set to 0
    """
    images_modified = images.copy()

    for idx, saliency_map in enumerate(saliency_maps):
        images_modified[idx][_saliency_selection_mask(
            saliency_map, percentile, sign, image=images[idx],
            rng=np.random.default_rng([seed, idx]))] = 0

    return images_modified


def build_high_saliency_exclusion_masks(images, saliency_maps, percentile=90, sign='postop',
                                       invert=False, seed=0, priors=None):
    """Mask of pixels to remove.

    ``saliency_maps`` is any ``(N, H, W)`` explanation array -- Integrated-Gradients
    saliency maps, a single RFAM rank, or any future explanation method's output. This
    function has no knowledge of how the map was produced.

    With ``invert=False`` the selected (most-attributed) pixels are removed: the
    standard ROAR direction. With ``invert=True`` everything *except* the selection is
    removed, i.e. keep-and-retrain -- so ``sign='positive', percentile=0, invert=True``
    keeps only strictly positive pixels and discards negatives and zero-attribution
    background alike.

    ``priors`` (sign='class-prior' only): one (H, W) prior per image, see class_prior_maps.
    """
    exclusion_masks = np.zeros_like(images, dtype='uint8')
    for idx, saliency_map in enumerate(saliency_maps):
        # The random controls draw from a stream seeded by (experiment seed, image index),
        # so a run is reproducible from the same top-level seed the data split uses, and
        # every image still gets an independent draw.
        selected = _saliency_selection_mask(
            saliency_map, percentile, sign, image=images[idx],
            rng=np.random.default_rng([seed, idx]),
            prior=None if priors is None else priors[idx])
        exclusion_masks[idx][~selected if invert else selected] = 1
    return exclusion_masks
