"""Faithfulness Estimate on the tissue mask.

Alvarez-Melis & Jaakkola (2018, NeurIPS, sec. 5.3) correlate the drop in the model's output
when features are removed with the relevance the explanation gave them; quantus implements it
as ``FaithfulnessEstimate``: sort the pixels by attribution, remove one band of
``features_in_step`` pixels at a time (non-cumulative), and correlate each band's attribution
sum with the drop in the target's logit.

This version differs from quantus in one way: the bands are cut from the TISSUE pixels only
(``image > 0``, the mask every other part of the pipeline uses), in ``n_bands`` equal shares.
quantus sorts all H*W pixels, so on a masked image most bands would be background, whose
attribution is exactly 0 and whose removal changes nothing; those (0, 0) points would sit
between the positive and negative bands and inflate the correlation.

It replaces quantus ``FaithfulnessCorrelation`` (user, 2026-11-08). As configured, that metric
set half of the map's non-zero pixel COUNT to black per run, drawn uniformly from all pixels
regardless of attribution value or sign, over 20 runs: positive and negative attributions
cancelled in every subset, the 20 attribution sums barely differed, and every run wrecked the
texture, so its values said little about the map.

Removed pixels are set to ``baseline`` (0, quantus "black" for these images). That moves them
to the background, so the mask shrinks by the same share in every band: a near-constant offset
on all drops rather than a difference between bands.
"""
import numpy as np
import torch
from scipy import stats

N_BANDS = 20     # 5% of the tissue per band


def tissue_bands(image, attribution, n_bands=N_BANDS):
    """Flat indices of the tissue pixels in ``n_bands`` near-equal bands, highest attribution
    first (ties keep pixel order). Empty if the image has fewer tissue pixels than bands."""
    tissue = np.flatnonzero(np.asarray(image).reshape(-1) > 0)
    if len(tissue) < n_bands:
        return []
    values = np.asarray(attribution, dtype='float64').reshape(-1)[tissue]
    return np.array_split(tissue[np.argsort(-values, kind='stable')], n_bands)


def faithfulness_estimate(predict, image, attribution, target, n_bands=N_BANDS, baseline=0.0):
    """(Pearson, Spearman) between the bands' attribution sums and the drops of logit
    ``target`` when each band alone is set to ``baseline``. ``predict`` maps an (N, H, W)
    float64 array to (N, classes) logits. NaN when either side is constant or there is too
    little tissue for ``n_bands`` bands."""
    image = np.asarray(image, dtype='float64')
    bands = tissue_bands(image, attribution, n_bands)
    if not bands:
        return float('nan'), float('nan')
    batch = np.repeat(image[None], len(bands) + 1, axis=0)
    flat = batch.reshape(len(batch), -1)
    for k, band in enumerate(bands, start=1):
        flat[k, band] = baseline
    score = np.asarray(predict(batch), dtype='float64')[:, int(target)]
    drops = score[0] - score[1:]
    values = np.asarray(attribution, dtype='float64').reshape(-1)
    sums = np.array([values[band].sum() for band in bands])
    if np.ptp(sums) == 0 or np.ptp(drops) == 0:
        return float('nan'), float('nan')
    return float(stats.pearsonr(sums, drops)[0]), float(stats.spearmanr(sums, drops)[0])


def model_predict(model):
    """``predict`` for ``faithfulness_estimate`` from the explanation wrapper, which takes
    (N, 1, H, W) images and returns the classifier's logits."""
    def predict(batch):
        with torch.no_grad():
            return model(torch.from_numpy(np.ascontiguousarray(batch)[:, None])).float().cpu().numpy()
    return predict
