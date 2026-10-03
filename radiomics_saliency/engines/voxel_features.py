"""Voxel-based radiomic feature maps (RFAM) from radiomics_rs kernel matrices + torch.

Replaces PyRadiomics' voxel-based extraction as ``SaliencyMapGenerator`` configured it
(``_build_activation_extractor``): one feature, image discretised with ``binWidth``, a
``(2 * kernelRadius + 1)``-square kernel around every ROI voxel. PyRadiomics builds one
texture matrix per voxel in C and evaluates its features in numpy; here radiomics_rs
builds the per-voxel matrices for a chunk of voxels in parallel and the feature is
evaluated for the whole chunk at once in torch (on the GPU when one is given).

Each map is the feature the classifier was trained on, evaluated in the kernel:

* GLCM uses the config's single offset (``angle``, ``distance``) and GLRLM horizontal
  runs, as the classifier's matrices do (radiomics_rs ``texture_matrices``). PyRadiomics
  averaged both over every direction (all 4 * distance offsets at Chebyshev distance
  ``distance``), so GLCM configs differing only in angle got identical maps.
* GLSZM, GLDM and NGTDM follow PyRadiomics' C code and give PyRadiomics' maps
  (tests/test_voxel_features_vs_pyradiomics.py, scripts/rfam_fast_compare.py).
* Feature formulas are PyRadiomics' (the GLRLM/GLSZM/GLDM/NGTDM layers are the
  classifier's own, tested against PyRadiomics; GLCM is vectorised here over each voxel's
  kernel grey levels).
* Grey levels are discretised with ``binWidth`` in bins anchored at 0 (``anchor='zero'``),
  so binWidth 1 gives exactly the classifier's levels (intensity + 1, Ng = 256) and the
  map describes the same feature SRFAMap attributes. PyRadiomics anchors the bins at the
  ROI minimum (``anchor='roi_min'``), which shifts every level and changes level-dependent
  features (JointAverage, Busyness, ...); that mode exists to test against PyRadiomics.

A voxel whose GLCM has no pair inside its kernel is NaN, as is any other undefined value;
rfam_engine folds NaN to 0.
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

import radiomics_rs

from nn.pytorch.radiomics.gldm import GldmFeatures
from nn.pytorch.radiomics.glrlm import GlrlmFeatures
from nn.pytorch.radiomics.glszm import GlszmFeatures
from nn.pytorch.radiomics.ngtdm import NgtdmFeatures
from radiomics_saliency.feature_extraction import get_method_features_list

# Elements of the largest per-chunk matrix tensor. A GLCM on a kernel with 12 grey levels
# is 12 x 12 per voxel, so this is ~100k voxels per chunk.
CHUNK_ELEMENTS = 1 << 24

_EPS = float(np.spacing(1))

# torch's batched CPU eigvalsh loops over the batch on one core; splitting the batch over
# threads (the solver releases the GIL) is ~3.5x faster on 16 cores.
_EIGEN_POOL = ThreadPoolExecutor(max_workers=os.cpu_count() or 1)

_LAYERS = {
    'glrlm': GlrlmFeatures(),
    'glszm': GlszmFeatures(),
    'gldm': GldmFeatures(),
    'ngtdm': NgtdmFeatures(),
}


def _eigvalsh(m):
    if m.device.type != 'cpu' or m.shape[0] < 1024:
        return torch.linalg.eigvalsh(m)
    parts = torch.chunk(m, 4 * _EIGEN_POOL._max_workers)
    return torch.cat(list(_EIGEN_POOL.map(torch.linalg.eigvalsh, parts)))


def roi_mask(image: np.ndarray) -> np.ndarray:
    """The RFAM mask: every non-zero pixel. A frame with one value everywhere gets its
    corner removed, as generate_activation_map does, because PyRadiomics needs a
    non-trivial mask."""
    mask = image > 0
    if np.unique(mask).shape[0] == 1:
        mask = mask.copy()
        mask[0, 0] = False
    return mask


def discretize(image: np.ndarray, mask: np.ndarray, bin_width: float, anchor: str = 'zero') -> np.ndarray:
    """Fixed-bin-width discretisation: level = floor((v - low) / bin_width) + 1 inside the
    ROI, 0 outside. ``anchor='zero'``: low = 0, the classifier's levels at binWidth 1
    (intensity + 1). ``anchor='roi_min'``: PyRadiomics (imageoperations.binImage), low =
    the largest multiple of ``bin_width`` at or below the ROI minimum."""
    values = image[mask].astype(np.float64)
    if anchor == 'zero':
        low = 0.0
    elif anchor == 'roi_min':
        low = values.min() - (values.min() % bin_width)
    else:
        raise ValueError(f'unknown anchor {anchor}')
    levels = np.zeros(image.shape, dtype=np.uint16)
    levels[mask] = (np.floor((values - low) / bin_width) + 1).astype(np.uint16)
    return levels


def grey_level_count(image: np.ndarray, mask: np.ndarray, bin_width: float, anchor: str) -> int:
    """Ng in the GLCM formulas that use it (Idmn, Idn). PyRadiomics: the highest level in
    the ROI. Zero-anchored: every level the 8-bit range can take, ceil(256 / bin_width) --
    256 at binWidth 1, the classifier's GlcmFeatures(gray_levels=256)."""
    if anchor == 'zero':
        return int(np.ceil(256 / bin_width))
    return int(discretize(image, mask, bin_width, anchor).max())


def _chunks(boxes, per_box_elements):
    step = max(1, CHUNK_ELEMENTS // max(1, per_box_elements))
    for start in range(0, len(boxes), step):
        yield np.ascontiguousarray(boxes[start:start + step])


def kernel_boxes(coords: np.ndarray, radius: int, shape) -> np.ndarray:
    """Inclusive (r0, r1, c0, c1) sliding-window kernels around ``coords`` (V, 2), clipped
    to an image of ``shape``."""
    rows, cols = shape
    return np.stack([np.maximum(coords[:, 0] - radius, 0), np.minimum(coords[:, 0] + radius, rows - 1),
                     np.maximum(coords[:, 1] - radius, 0), np.minimum(coords[:, 1] + radius, cols - 1)],
                    axis=1).astype(np.int64)


def _sorted_chunks(sorted_counts):
    """(start, end) chunks over voxels sorted by kernel level count, each holding at most
    CHUNK_ELEMENTS matrix entries at its largest (last) voxel's size."""
    start, n = 0, len(sorted_counts)
    while start < n:
        end = n
        while True:
            k = int(sorted_counts[end - 1])
            limit = start + max(1, CHUNK_ELEMENTS // (k * k))
            if end <= limit:
                break
            end = limit
        yield start, end
        start = end


def _glcm_values(P, levels, ng, name, eigen_device='cpu'):
    """One GLCM feature per voxel: ``P`` is (B, K, K) counts over each voxel's own kernel
    grey levels ``levels`` (B, K) -- see radiomics_rs ``region_glcm``; ``ng`` is
    PyRadiomics' Ng, the highest level in the ROI. A voxel without pairs is NaN.
    ``eigen_device`` is where MCC's eigen-solves run (None: wherever ``P`` is)."""
    total = P.sum(dim=(1, 2))
    empty = total == 0
    P = P / torch.where(empty, torch.ones_like(total), total)[:, None, None]
    i = levels[:, :, None]
    j = levels[:, None, :]
    px = P.sum(dim=2)
    py = P.sum(dim=1)
    ux = (px * levels).sum(-1)
    uy = (py * levels).sum(-1)
    uxm = ux[:, None, None]
    uym = uy[:, None, None]

    def binned(index, bins):
        flat = P.reshape(P.shape[0], -1)
        index = index.long().reshape(P.shape[0], -1)
        return torch.zeros(P.shape[0], bins, dtype=P.dtype, device=P.device).scatter_add_(1, index, flat)

    def p_diff():
        return binned((i - j).abs(), ng), torch.arange(ng, device=P.device, dtype=P.dtype)

    def p_sum():
        return binned(i + j - 2, 2 * ng - 1), torch.arange(2, 2 * ng + 1, device=P.device, dtype=P.dtype)

    def entropy(p, dims):
        return -(p * torch.log2(p + _EPS)).sum(dim=dims)

    if name == 'Autocorrelation':
        v = (P * (i * j)).sum(dim=(1, 2))
    elif name == 'JointAverage':
        v = ux
    elif name in ('ClusterProminence', 'ClusterShade', 'ClusterTendency'):
        power = {'ClusterProminence': 4, 'ClusterShade': 3, 'ClusterTendency': 2}[name]
        v = (P * ((i + j) - uxm - uym) ** power).sum(dim=(1, 2))
    elif name == 'Contrast':
        v = (P * (i - j) ** 2).sum(dim=(1, 2))
    elif name == 'Correlation':
        sigx = (P * (i - uxm) ** 2).sum(dim=(1, 2)).sqrt()
        sigy = (P * (j - uym) ** 2).sum(dim=(1, 2)).sqrt()
        corm = (P * (i - uxm) * (j - uym)).sum(dim=(1, 2))
        v = corm / (sigx * sigy + _EPS)
        v = torch.where(sigx * sigy == 0, torch.ones_like(v), v)
    elif name in ('DifferenceAverage', 'DifferenceEntropy', 'DifferenceVariance', 'Idm', 'Idmn',
                  'Id', 'Idn', 'InverseVariance'):
        pd, k = p_diff()
        if name == 'DifferenceAverage':
            v = (pd * k).sum(-1)
        elif name == 'DifferenceEntropy':
            v = entropy(pd, -1)
        elif name == 'DifferenceVariance':
            avg = (pd * k).sum(-1, keepdim=True)
            v = (pd * (k - avg) ** 2).sum(-1)
        elif name == 'Idm':
            v = (pd / (1 + k ** 2)).sum(-1)
        elif name == 'Idmn':
            v = (pd / (1 + k ** 2 / ng ** 2)).sum(-1)
        elif name == 'Id':
            v = (pd / (1 + k)).sum(-1)
        elif name == 'Idn':
            v = (pd / (1 + k / ng)).sum(-1)
        else:
            v = (pd[:, 1:] / k[1:] ** 2).sum(-1)
    elif name == 'JointEnergy':
        v = (P ** 2).sum(dim=(1, 2))
    elif name == 'JointEntropy':
        v = entropy(P, (1, 2))
    elif name in ('Imc1', 'Imc2'):
        hxy = entropy(P, (1, 2))
        pxpy = px[:, :, None] * py[:, None, :]
        if name == 'Imc1':
            hx = entropy(px, -1)
            hy = entropy(py, -1)
            hxy1 = -(P * torch.log2(pxpy + _EPS)).sum(dim=(1, 2))
            div = torch.fmax(hx, hy)
            v = torch.where(div != 0, (hxy - hxy1) / torch.where(div != 0, div, torch.ones_like(div)),
                            torch.zeros_like(div))
        else:
            hxy2 = entropy(pxpy, (1, 2))
            # HXY2 >= HXY exactly; rounding can make the radicand slightly negative, which
            # would be NaN. 0 there, as in the classifier's GlcmFeatures.
            v = (1 - torch.exp(-2 * (hxy2 - hxy))).clamp_min(0).sqrt()
    elif name == 'MaximumProbability':
        v = P.amax(dim=(1, 2))
    elif name in ('SumAverage', 'SumEntropy'):
        ps, k = p_sum()
        v = (ps * k).sum(-1) if name == 'SumAverage' else entropy(ps, -1)
    elif name == 'SumSquares':
        v = (P * (i - uxm) ** 2).sum(dim=(1, 2))
    elif name == 'MCC':
        # Q = sum_k P_ik P_jk / (px_i py_k) is similar to M @ M with the symmetric
        # M = P / sqrt(px_i px_j) (the GLCM is symmetric, so px == py), so its eigenvalues
        # are the squares of M's. Rows of absent levels are zero in both.
        root = px.sqrt()
        denom = root[:, :, None] * root[:, None, :]
        m = torch.where(denom > 0, P / torch.where(denom > 0, denom, torch.ones_like(denom)), torch.zeros_like(P))
        # Many small symmetric solves. By default they run on the CPU: LAPACK is ~20x
        # faster here than the batched float64 GPU solver, and the GPU solver fails to
        # converge on some kernels (kermany sample 0) that numpy's eigvals handles.
        # Forward-only: this map is never differentiated, unlike the classifier's
        # GlcmFeatures MCC, whose power iteration exists for gradient flow.
        if eigen_device is not None:
            m = m.to(eigen_device)
        eig = _eigvalsh(m).to(P.device) ** 2
        v = eig.sort(dim=-1).values[:, -2].sqrt()
    else:
        raise ValueError(f'unknown GLCM feature {name}')
    return torch.where(empty, torch.full_like(v, float('nan')), v)


@torch.no_grad()
def region_values(levels: np.ndarray, boxes: np.ndarray, method: str, feature_name: str, settings: dict,
                  glcm_ng: int, neighbourhood: str, device='cpu', dtype=torch.float64,
                  mcc_eigen_device='cpu', glszm_max_size: int = 0) -> torch.Tensor:
    """One feature value per box (V,), from the discretised image ``levels`` (0 outside the
    ROI) and inclusive (r0, r1, c0, c1) ``boxes`` (V, 4): sliding-window kernels or Vuong
    patches. ``glcm_ng`` is Ng in the GLCM formulas (``grey_level_count``);
    ``neighbourhood`` is GLDM/NGTDM's 'ring' (PyRadiomics) or 'window' (the classifier).
    ``glszm_max_size`` > 0 clips larger zones into the last column (the classifier's
    GLSZM); 0 keeps every size (PyRadiomics). NaN where the feature is undefined (a GLCM
    without pairs)."""
    boxes = np.ascontiguousarray(boxes, dtype=np.int64)
    ng = int(levels.max())
    if method == 'glcm':
        angle, distance = int(settings['angle']), int(settings['distance'])
        # Chunks of boxes with similar level counts, so each chunk's compact matrices are
        # padded to little more than their own size.
        counts = radiomics_rs.region_level_counts(levels, boxes).astype(np.int64)
        order = np.argsort(counts, kind='stable')
        sorted_boxes = np.ascontiguousarray(boxes[order])
        sorted_counts = np.maximum(counts[order], 2)
        values = []
        for start, end in _sorted_chunks(sorted_counts):
            P, box_levels = radiomics_rs.region_glcm(levels, sorted_boxes[start:end], angle, distance)
            P = torch.from_numpy(P).to(device=device, dtype=dtype)
            box_levels = torch.from_numpy(box_levels.astype(np.int64)).to(device=device, dtype=dtype)
            values.append(_glcm_values(P, box_levels, glcm_ng, feature_name, mcc_eigen_device))
        values = torch.cat(values)
        out = torch.empty_like(values)
        out[torch.from_numpy(order).to(values.device)] = values
        return out
    column = _feature_column(method, feature_name)
    layer = _LAYERS[method].to(device)
    areas = (boxes[:, 1] - boxes[:, 0] + 1) * (boxes[:, 3] - boxes[:, 2] + 1)
    if method == 'glrlm':
        build = lambda b: radiomics_rs.region_glrlm(levels, b, ng)
        width = int((boxes[:, 3] - boxes[:, 2] + 1).max())
    elif method == 'glszm':
        build = lambda b: radiomics_rs.region_glszm(levels, b, ng, glszm_max_size)
        width = int(areas.max()) if glszm_max_size <= 0 else min(int(areas.max()), glszm_max_size)
    elif method == 'gldm':
        delta = int(settings['delta'])
        build = lambda b: radiomics_rs.region_gldm(levels, b, ng, int(settings['alpha']), delta, neighbourhood)
        width = (2 * delta + 1) ** 2
    elif method == 'ngtdm':
        delta = int(settings['delta'])
        build = lambda b: radiomics_rs.region_ngtdm(levels, b, ng, delta, neighbourhood)
        # The matrix is Ng x 3, but NgtdmFeatures builds Ng x Ng pairwise tensors
        # (Busyness, Complexity, Strength), so size chunks by those.
        width = ng
    else:
        raise ValueError(f'unknown method {method}')
    values = []
    for chunk in _chunks(boxes, ng * width):
        P = torch.from_numpy(build(chunk)).to(device=device, dtype=dtype)
        values.append(layer(P)[:, column])
    return torch.cat(values)


@torch.no_grad()
def feature_map(image: np.ndarray, method: str, feature_name: str, settings: dict,
                bin_width: float, kernel_radius: int, device='cpu', dtype=torch.float64,
                mcc_eigen_device='cpu', anchor: str = 'zero') -> np.ndarray:
    """Sliding-window map of one radiomic feature on the full frame: float32, 0 outside
    the ROI, NaN where the feature is undefined.

    ``settings`` is the feature config entry: ``angle``/``distance`` for GLCM,
    ``alpha``/``delta`` for GLDM, ``delta`` for NGTDM. ``mcc_eigen_device`` is where GLCM
    MCC's eigen-solves run (None: on ``device``). ``anchor`` places the grey-level bins
    (see ``discretize``). GLDM/NGTDM use PyRadiomics' ring neighbourhood.
    """
    image = np.asarray(image)
    assert image.ndim == 2
    mask = roi_mask(image)
    levels = discretize(image, mask, bin_width, anchor)
    coords = np.argwhere(mask).astype(np.int64)
    if method == 'glcm' and feature_name == 'MCC' and len(np.unique(levels[mask])) < 2:
        # PyRadiomics' value for a flat ROI (one grey level): there is no second
        # eigenvalue.
        out = torch.ones(len(coords), dtype=dtype)
    else:
        out = region_values(levels, kernel_boxes(coords, kernel_radius, image.shape), method, feature_name,
                            settings, grey_level_count(image, mask, bin_width, anchor), 'ring',
                            device=device, dtype=dtype, mcc_eigen_device=mcc_eigen_device)
    result = np.zeros(image.shape, dtype=np.float32)
    result[coords[:, 0], coords[:, 1]] = out.detach().cpu().numpy().astype(np.float32)
    return result


def _feature_column(method, feature_name):
    names = get_method_features_list(method)
    for column, name in names.items():
        if name == feature_name:
            return column
    raise ValueError(f'{method} has no feature {feature_name}')
