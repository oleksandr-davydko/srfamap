"""Image preprocessing applied to every image a run loads, before any texture computation.

Grey-level quantisation (2026-10-27, review weakness 5: "grey-level binning never varied"):
the classifier's texture matrices use the raw 8-bit levels. ``--grey-levels L`` maps the
tissue levels 1..255 onto 1..L before features, maps, RFAMs and KAR/ROAR are computed, so
the whole run sees the coarser image. 0 stays 0: the pipeline treats 0 as background
(``image > 0``), and no tissue pixel may become background by quantisation.
"""
import numpy as np


def quantise_grey_levels(images, levels):
    """uint8 images with tissue values 1..255 mapped to 1..``levels`` (equal-width bins)
    and 0 kept at 0. ``levels`` = 256 returns the images unchanged."""
    levels = int(levels)
    if not 2 <= levels <= 256:
        raise ValueError(f'grey levels must be in [2, 256]; got {levels}')
    images = np.asarray(images)
    if levels == 256:
        return images
    v = images.astype(np.int32)
    q = 1 + ((v - 1) * levels) // 255
    return np.where(v > 0, q, 0).astype(np.uint8)
