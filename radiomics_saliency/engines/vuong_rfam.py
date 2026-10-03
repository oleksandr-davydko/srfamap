"""Radiomics feature activation maps as Vuong et al. define them.

Vuong D, Tanadini-Lang S, et al. Radiomics Feature Activation Maps as a New Tool for
Signature Interpretability. Front. Oncol. 2020;10:578895, doi:10.3389/fonc.2020.578895
(section "Creation of Activation Maps Based on Local Radiomics"):

1. Local features are computed on NON-OVERLAPPING patches tiled over the ROI, the tiling
   placed "to cover the entire ROI with a minimum number of patches"; every ROI voxel of
   a patch takes the patch's value.
2. Patches with few ROI voxels are discarded: fewer than 9 of a 3x3x3 patch's 27, i.e.
   a third (``config.vuong_min_roi_fraction``).
3. Local and global features share one discretisation (and, by extension, one feature
   definition), so the local value is comparable with the global one. Patches use the
   classifier's raw 256 grey levels and its texture definitions (single GLCM offset,
   horizontal runs, GLDM/NGTDM window), computed by the batched radiomics_rs + torch
   path; a patch covering the whole image gives the image's global feature (tested).
4. The map is binary: a patch is activated when its feature value is larger than the
   training cohort's median of the global feature (``median_activation``).

Adapted to this project: 2D square patches of ``config.vuong_patch_size`` (Vuong used
3x3x3 at distance 1 and recommends larger patches for larger texture distances; the
configs here reach GLCM distance 3 and GLDM delta 5). Vuong's GTV / rim labelling of
patches is specific to their study (tumour contour) and has no counterpart here.

This is the comparison baseline for the sliding-window RFAM (engines/voxel_features.py),
selected with ``config.activation_method = 'vuong'``.
"""
import math

import numpy as np
import torch

from radiomics_saliency.engines import voxel_features


def place_patches(roi: np.ndarray, patch_size: int):
    """Grid offset of the non-overlapping patch tiling that covers the ROI with the fewest
    patches, as Vuong et al. place theirs. Returns (row_offset, col_offset): patches start
    at rows row_offset + k * patch_size (k may be -1) and likewise for columns, clipped to
    the image. Ties go to the smallest offset, so the placement is deterministic."""
    rows, cols = roi.shape
    best, best_count = (0, 0), None
    for row_offset in range(patch_size):
        row_starts = range(row_offset - patch_size, rows, patch_size)
        # ROI presence per (patch row, column).
        row_any = np.stack([roi[max(0, r):max(0, r + patch_size)].any(axis=0) for r in row_starts])
        for col_offset in range(patch_size):
            col_starts = range(col_offset - patch_size, cols, patch_size)
            count = sum(int(row_any[:, max(0, c):max(0, c + patch_size)].any(axis=1).sum()) for c in col_starts)
            if best_count is None or count < best_count:
                best, best_count = (row_offset, col_offset), count
    return best


def patches(roi: np.ndarray, patch_size: int, min_roi_fraction: float):
    """The kept patches as (row0, row1, col0, col1) slices bounds (end exclusive): the
    minimal tiling of ``place_patches``, without patches holding fewer than
    ``ceil(min_roi_fraction * patch_size ** 2)`` ROI voxels."""
    rows, cols = roi.shape
    row_offset, col_offset = place_patches(roi, patch_size)
    minimum = math.ceil(min_roi_fraction * patch_size * patch_size)
    kept = []
    for r in range(row_offset - patch_size, rows, patch_size):
        for c in range(col_offset - patch_size, cols, patch_size):
            r0, r1, c0, c1 = max(0, r), min(rows, r + patch_size), max(0, c), min(cols, c + patch_size)
            if r1 <= r0 or c1 <= c0:
                continue
            n_roi = int(roi[r0:r1, c0:c1].sum())
            if n_roi and n_roi >= minimum:
                kept.append((r0, r1, c0, c1))
    return kept


@torch.no_grad()
def patch_feature_map(image: np.ndarray, method: str, feature_name: str, settings: dict,
                      patch_size: int, min_roi_fraction: float, device='cpu',
                      mcc_eigen_device='cpu') -> np.ndarray:
    """Vuong's local feature map before thresholding: float32, each kept patch's ROI
    pixels hold the patch's value of the classifier feature (``method``, ``settings`` =
    the classifier's config entry); every other pixel (outside the ROI or in a dropped
    patch) is NaN, so it can never be activated. A feature undefined on a patch is 0, as
    the classifier's global features record it.

    The patches go through the batched radiomics_rs + torch path of the sliding-window
    RFAM with the classifier's settings -- raw grey levels (binWidth 1 from 0, Ng 256) and
    its GLDM/NGTDM window neighbourhood -- which gives the classifier's values
    (tests/test_vuong_rfam.py: a patch covering the image equals the global feature).
    """
    image = np.ascontiguousarray(np.asarray(image))
    assert image.ndim == 2
    roi = image > 0
    result = np.full(image.shape, np.nan, dtype=np.float32)
    kept = patches(roi, patch_size, min_roi_fraction)
    if not kept:
        return result
    levels = voxel_features.discretize(image, roi, 1, 'zero')
    boxes = np.array([(r0, r1 - 1, c0, c1 - 1) for r0, r1, c0, c1 in kept], dtype=np.int64)
    values = voxel_features.region_values(levels, boxes, method, feature_name, settings,
                                          voxel_features.grey_level_count(image, roi, 1, 'zero'), 'window',
                                          device=device, mcc_eigen_device=mcc_eigen_device,
                                          glszm_max_size=int(settings.get('max_size', 0)))
    values = torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0).cpu().numpy()
    for (r0, r1, c0, c1), value in zip(kept, values):
        result[r0:r1, c0:c1][roi[r0:r1, c0:c1]] = value
    return result
