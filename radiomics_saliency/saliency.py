"""Backward-compatible shim.

The contents of this module were split into an engine layer:
  engines/selection.py       - pixel-selection masks (already explanation-method agnostic)
  engines/saliency_engine.py - SaliencyMapGenerator, saliency-map caching
  engines/rfam_engine.py     - RFAM (activation-map) per-rank caching

This module re-exports the old names so any code still importing from
``radiomics_saliency.saliency`` keeps working unchanged. New code should import from the
engine modules directly.
"""
import re

import numpy as np

from radiomics_saliency.engines.rfam_engine import MAX_ACTIVATION_RANK, generate_and_cache_activation_ranks
from radiomics_saliency.engines.saliency_engine import (
    SaliencyMapGenerator,
    _place_feature_map,
    generate_and_cache_saliency_maps,
)
from radiomics_saliency.engines.selection import (
    _saliency_selection_mask,
    _select_top_count,
    _share_count,
    build_high_saliency_exclusion_masks,
    remove_high_saliency_pixels,
)

__all__ = [
    'MAX_ACTIVATION_RANK', 'SaliencyMapGenerator',
    'generate_and_cache_activation_maps', 'generate_and_cache_saliency_maps',
    'build_high_saliency_exclusion_masks', 'remove_high_saliency_pixels',
]

_OLD_CACHE_PATH_RE = re.compile(r'^(?P<model_path>.*)/maps/(?P<split>train|dev|test)_activation_r\d+_raw\.npy$')


def generate_and_cache_activation_maps(images, image_features, predicted_labels, medians,
                                       saliency_map_generator, cache_path, ranks=1,
                                       description="Activation maps"):
    """Deprecated: caching is now per-rank (see engines/rfam_engine.py), not one combined
    (N, ranks, H, W) file. This wrapper exists only for old call sites still using the
    original cache-path convention (``{model_path}/maps/{split}_activation_r{ranks}_raw.npy``);
    it delegates to the per-rank cache and reassembles the old combined shape."""
    match = _OLD_CACHE_PATH_RE.match(cache_path)
    if not match:
        raise ValueError(
            f"generate_and_cache_activation_maps (deprecated shim) expects cache_path of "
            f"the form '<model_path>/maps/{{train,dev,test}}_activation_r<N>_raw.npy'; "
            f"got '{cache_path}'. New code should call "
            f"engines.rfam_engine.generate_and_cache_activation_ranks directly.")
    model_path = match.group('model_path')
    split = match.group('split')
    per_rank = generate_and_cache_activation_ranks(
        images, image_features, predicted_labels, medians, saliency_map_generator,
        model_path, split, range(1, int(ranks) + 1), description=description)
    return np.stack([per_rank[r] for r in range(1, int(ranks) + 1)], axis=1).astype('float32')
