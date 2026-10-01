"""Shared fixtures for the texture-layer tests.

Inputs are the repository's own texture matrices (radiomics_rs) computed from
deterministic synthetic 64x64 textures, so the tests need no dataset files and every
matrix is exactly what the layers receive in the pipeline.
"""
import functools
import os
import sys

import numpy as np
import pytest
import torch
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from radiomics_saliency import config  # noqa: E402

config.device = torch.device('cpu')

from radiomics_saliency.feature_extraction import get_texture_matrices  # noqa: E402
from radiomics_saliency.steps.features import build_extraction_parameters  # noqa: E402


@functools.lru_cache(maxsize=None)
def _textures():
    """Smooth fields at several correlation lengths plus pixel noise, quantised to
    0..255: sparse, asymmetric co-occurrence matrices like the 64px chest X-rays'.
    One image carries a zero background region, like a masked dataset."""
    rng = np.random.default_rng(0)
    images = []
    for sigma in (0.5, 1.5, 3.0, 6.0):
        field = ndimage.gaussian_filter(rng.normal(size=(64, 64)), sigma)
        field = field + 0.15 * field.std() * rng.normal(size=(64, 64))
        field = (field - field.min()) / (field.max() - field.min())
        images.append(np.round(field * 254 + 1).astype(np.uint8))
    masked = images[2].copy()
    masked[:20, :24] = 0
    images.append(masked)
    return images


def _synthetic(shape, sigma, seed):
    rng = np.random.default_rng(seed)
    field = ndimage.gaussian_filter(rng.normal(size=shape), sigma)
    field = field + 0.15 * field.std() * rng.normal(size=shape)
    field = (field - field.min()) / (field.max() - field.min())
    return np.round(field * 254 + 1).astype(np.uint8)


@functools.lru_cache(maxsize=None)
def _non_square():
    """Rows != columns: several historical bugs swapped the two axes."""
    tall = _synthetic((64, 40), 1.5, 1)
    wide = _synthetic((48, 64), 3.0, 2)
    wide[:12, :20] = 0                       # background block
    return [tall, wide]


@functools.lru_cache(maxsize=None)
def _large():
    """256 px, the liver images' size."""
    image = _synthetic((256, 256), 4.0, 3)
    image[:40, :60] = 0
    return [image]


@functools.lru_cache(maxsize=None)
def _kermany():
    """Real 64px chest X-rays (see tests/data/README.md)."""
    return list(np.load(os.path.join(os.path.dirname(__file__), 'data', 'kermany_samples.npz'))['images'])


@functools.lru_cache(maxsize=None)
def _liver():
    """Two real masked 256px liver ultrasound images (see tests/data/README.md)."""
    return list(np.load(os.path.join(os.path.dirname(__file__), 'data', 'liver_samples.npz'))['images'])


IMAGE_SETS = {
    'synthetic64': _textures,
    'non_square': _non_square,
    'large256': _large,
    'kermany': _kermany,
    'liver': _liver,
}


@pytest.fixture(scope='session')
def extraction_parameters():
    return build_extraction_parameters(64)


@pytest.fixture(scope='session')
def matrices_by_config(extraction_parameters):
    """{config index: [matrix per image]} for all 14 texture configurations."""
    per_image = [get_texture_matrices(image, extraction_parameters) for image in _textures()]
    return {k: [np.asarray(m[k], dtype=np.float64) for m in per_image]
            for k in range(len(extraction_parameters))}
