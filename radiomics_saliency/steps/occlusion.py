"""Occlusion maps (engines/occlusion.py): generate-or-load the train/dev/test caches.

Caches: maps/<split>_occlusion_raw.npy with maps/<split>_occlusion_raw_meta.json holding
occlusion_settings(); a cache made under other settings is refused unless regenerated.
Train/dev maps are read only by the occlusion KAR/ROAR conditions, test by those and by
any later metrics.
"""
import json
import os

import numpy as np

from radiomics_saliency.engines.occlusion import OcclusionExplainer, default_patch, occlusion_settings

SPLITS = ('train', 'dev', 'test')


def cache_path(model_path, split):
    return f'{model_path}/maps/{split}_occlusion_raw.npy'


def _meta_path(path):
    return os.path.splitext(path)[0] + '_meta.json'


def load_cached(path, expected=None):
    meta = _meta_path(path)
    if not os.path.exists(path) or not os.path.exists(meta):
        raise FileNotFoundError(f'{path} (or its meta file) not found: run --step occlusion first.')
    if expected is not None:
        with open(meta) as f:
            found = json.load(f)
        if found != expected:
            raise RuntimeError(f'{path} was made under other occlusion settings '
                               f'(found {found}, current {expected}); regenerate it.')
    return np.load(path)


def run(images_train, images_dev, images_test,
        predicted_labels_train, predicted_labels_dev, predicted_labels_test,
        saliency_map_generator, model_path, *, occlusion_patch=0, occlusion_stride=0,
        occlusion_workers=8, regenerate_occlusion=False, **kwargs):
    """Returns {'train', 'dev', 'test'} -> (N, H, W) occlusion maps."""
    patch, stride = default_patch(images_test.shape[1], occlusion_patch, occlusion_stride)
    # Same score as the SRFAMap of this run (--attribution-mode).
    target = getattr(saliency_map_generator, 'attribution_mode', 'pairwise')
    settings = occlusion_settings(patch, stride, target)
    print(f'Occlusion: patch {patch}, stride {stride}, target {target}, {int(occlusion_workers)} threads')
    inputs = {'train': (images_train, predicted_labels_train), 'dev': (images_dev, predicted_labels_dev),
              'test': (images_test, predicted_labels_test)}
    maps = {}
    os.makedirs(f'{model_path}/maps', exist_ok=True)
    with OcclusionExplainer(saliency_map_generator.wrapped_mlp, saliency_map_generator.feature_configs,
                            saliency_map_generator.device, patch, stride, workers=occlusion_workers,
                            target=target) as explainer:
        for split in SPLITS:
            path = cache_path(model_path, split)
            if os.path.exists(path) and not regenerate_occlusion:
                maps[split] = load_cached(path, settings)
                continue
            images, predicted = inputs[split]
            maps[split] = explainer.explain(images, predicted, f'{split.capitalize()} occlusion maps')
            np.save(path, maps[split])
            with open(_meta_path(path), 'w') as f:
                json.dump(settings, f, indent=2)
    return maps
