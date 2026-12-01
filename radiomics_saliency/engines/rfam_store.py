"""Shared store of RFAM maps per (image, feature), so one map serves every split.

A sliding-window RFAM without the median threshold (config.activation_method 'sliding',
activation_median_threshold off) is the feature evaluated in a kernel around each pixel of
the image: it depends on the image and the global feature only, never on the model. The 20
models of a tree differ in which features they pick, not in the maps of a feature, so a
tree needs each (image, feature) map once (rank pilot, 2026-11-08: ranks 1-3 of the seven
five-fold trees are 698,400 per-split maps but 155,265 distinct ones).

Layout, one store per tree and RFAM variant, next to the split directories:

    <tree>/rfam_store/<variant>/feature_<index>.npy        (M, H, W) float32 maps
    <tree>/rfam_store/<variant>/feature_<index>_keys.json  the M image keys, in order
    <tree>/rfam_store/<variant>/extra/<key>_<index>.npy    single maps added later

``experiments/common/build_rfam_store.py`` writes the feature files; a split's RFAM step
(rfam_engine with config.rfam_store) reads them and adds any missing map as an extra file.
The split's rank caches then hold references into the store instead of the maps
(rfam_engine.load_rank_cache assembles them), so the disk holds each map once.

An image's key is a hash of its pixels as the pipeline loads them (after any subsampling or
grey-level quantisation), so the same image has the same key in every split.

Vuong RFAMs (config.activation_method 'vuong', 2026-11-09) are binary: the patch feature map
thresholded at the split's training median of the global feature. Only the threshold depends
on the split (its training cohort), so the store holds the raw patch feature map, NaN outside
the ROI (image > 0), and a split's rank cache records each row's threshold next to its
reference; ``binarize`` turns a stored map into the split's binary map, exactly as
saliency_engine.median_activation does.
"""
import hashlib
import json
import os

import numpy as np

from radiomics_saliency import config


def image_key(image) -> str:
    return hashlib.sha1(np.ascontiguousarray(image).tobytes()).hexdigest()[:16]


def check_variant():
    """The store holds model-independent maps only: sliding-window maps without the median
    threshold, or Vuong's raw patch feature maps (their split-dependent threshold is applied
    on loading, see ``binarize``)."""
    if config.activation_method == 'vuong':
        return
    if config.activation_method != 'sliding' or config.activation_median_threshold:
        raise ValueError('the RFAM store holds sliding-window maps without the median threshold or Vuong '
                         f'patch maps only; got activation_method={config.activation_method!r}, '
                         f'activation_median_threshold={config.activation_median_threshold!r}')


def thresholded() -> bool:
    """Whether stored maps are thresholded per split on loading (Vuong)."""
    return config.activation_method == 'vuong'


def binarize(raw_map, threshold):
    """A stored Vuong map (raw patch feature values, NaN outside the ROI) as the split's
    binary RFAM: 1 where the local value exceeds ``threshold``, else 0 -- NaN (undefined or
    outside the ROI) counts as not activated, as in saliency_engine.median_activation."""
    return (np.nan_to_num(np.asarray(raw_map, dtype='float32'), nan=-np.inf) > threshold).astype('float32')


def store_dir(model_path: str, variant: str) -> str:
    """The store of the tree ``model_path`` (a split directory) belongs to."""
    return os.path.join(os.path.dirname(os.path.abspath(model_path)), 'rfam_store', variant)


def feature_path(directory: str, index: int) -> str:
    return os.path.join(directory, f'feature_{int(index):04d}.npy')


def extra_path(directory: str, key: str, index: int) -> str:
    return os.path.join(directory, 'extra', f'{key}_{int(index):04d}.npy')


def write_feature(directory: str, index: int, keys, maps):
    """Write one feature's maps; temporary names and renames, so a reader never sees a half
    file and the keys only appear once the maps are complete."""
    os.makedirs(directory, exist_ok=True)
    path = feature_path(directory, index)
    temp = f'{path}.{os.getpid()}.tmp.npy'
    np.save(temp, np.asarray(maps, dtype='float32'))
    os.replace(temp, path)
    keys_path = path[:-len('.npy')] + '_keys.json'
    with open(f'{keys_path}.{os.getpid()}.tmp', 'w') as f:
        json.dump(list(keys), f)
    os.replace(f'{keys_path}.{os.getpid()}.tmp', keys_path)


def write_extra(directory: str, key: str, index: int, image_map):
    path = extra_path(directory, key, index)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temp = f'{path}.{os.getpid()}.tmp.npy'
    np.save(temp, np.asarray(image_map, dtype='float32'))
    os.replace(temp, path)


class RfamStore:
    """Read access to one store; feature files are opened on first use, memory-mapped."""

    def __init__(self, directory: str):
        self.directory = directory
        self._features = {}

    def _feature(self, index):
        if index not in self._features:
            path = feature_path(self.directory, index)
            keys_path = path[:-len('.npy')] + '_keys.json'
            if os.path.exists(keys_path):
                keys = json.load(open(keys_path))
                self._features[index] = ({k: row for row, k in enumerate(keys)}, np.load(path, mmap_mode='r'))
            else:
                self._features[index] = ({}, None)
        return self._features[index]

    def get(self, key: str, index: int):
        """The map of feature ``index`` on image ``key``, or None when the store lacks it."""
        rows, maps = self._feature(int(index))
        if key in rows:
            return np.array(maps[rows[key]], dtype='float32')
        path = extra_path(self.directory, key, index)
        if os.path.exists(path):
            return np.load(path).astype('float32')
        return None
