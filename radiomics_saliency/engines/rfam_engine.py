"""Radiomic feature activation map (RFAM) generation and caching.

An RFAM is not an attribution map. For each image the classifier's feature vector is
attributed with Integrated Gradients, the top-N features are taken, and each is
re-extracted voxel-wise by PyRadiomics -- so a pixel's value is the *local value of an
important feature*, not that pixel's contribution to the decision. It is consequently
non-negative for most radiomic features, which is what makes the sign-restricted
selection modes (engines/selection.py) behave differently on RFAM input than on saliency
maps.

Caching is PER RANK: each rank is its own ``(N, H, W)`` .npy file (``rank_file_path``),
not one combined ``(N, ranks, H, W)`` file. This is what lets ROAR/KAR (steps/roar_kar_core.py)
take a plain file path to an explanation array and be agnostic to whether it came from
saliency generation or RFAM generation -- and it lets a split that already has rank1/rank2
cached skip straight to generating only rank3, rather than an all-or-nothing cache miss
regenerating every rank.

The RFAM-generating method itself (``generate_activation_map``) stays on
``SaliencyMapGenerator`` in ``engines/saliency_engine.py`` -- it shares that class's model
and IG machinery, so splitting it out would need cross-file ``self`` access for no benefit.
This module holds only the module-level per-rank caching orchestration.
"""
import csv
import os

import numpy as np
from tqdm import tqdm

from radiomics_saliency import config
from radiomics_saliency.engines.saliency_engine import SaliencyMapGenerator

# Highest feature rank an activation map may be built for. The metrics step wants the
# top 3, so 3 is the ceiling; a ROAR/KAR run generates only as many ranks as it actually
# needs -- but generating rank k always costs re-extracting ranks 1..k in one pass (the
# underlying IG-then-voxel-extraction primitive has no way to skip ahead to a single
# rank), so a run asking for the union of what ROAR and metrics need is the efficient
# shape: one pass up to the highest requested rank, not one pass per rank.
MAX_ACTIVATION_RANK = 3


def rank_file_path(model_path: str, split: str, rank: int) -> str:
    """The one place this naming formula is written. ``steps/rfam.py`` (which writes
    these files) and ``steps/roar_kar_core.py`` (which reads one, when ranking on
    activation maps) both call this instead of hand-building the string, so generator
    and consumer can never drift apart.

    The name encodes how the map was made, so changing any RFAM setting never picks up a
    cache built another way. PyRadiomics' raw maps at the settings every existing archive
    used (binWidth 5, kernel radius 3) keep their original name, so those archives stay
    readable."""
    if config.activation_method == 'vuong':
        return f'{model_path}/maps/{split}_activation_rank{int(rank)}_vuong_p{config.vuong_patch_size}_binary.npy'
    if config.activation_method != 'sliding':
        raise ValueError(f'unknown activation_method {config.activation_method!r}')
    backend = 'pyrad' if config.activation_backend == 'pyradiomics' else 'rs'
    legacy = (backend == 'pyrad' and config.activation_bin_width == 5 and config.activation_kernel_radius == 3)
    tag = '' if legacy else f'_{backend}_bw{config.activation_bin_width:g}_r{config.activation_kernel_radius}'
    kind = 'binary' if config.activation_median_threshold else 'raw'
    return f'{model_path}/maps/{split}_activation_rank{int(rank)}{tag}_{kind}.npy'


def generate_and_cache_activation_ranks(images, image_features, predicted_labels, medians,
                                        saliency_map_generator: SaliencyMapGenerator,
                                        model_path, split, ranks, ids=None,
                                        description="Activation maps"):
    """Ensure every rank in ``ranks`` has an up-to-date cache file for this split, and
    return all of them.

    Args:
        ranks: iterable of ints in 1..MAX_ACTIVATION_RANK.
        ids: optional per-image identifiers for the companion feature-name CSV
            (``maps/{split}_activation_top_features.csv``); defaults to 0..N-1.

    Returns:
        {rank: (N, H, W) float32 array} for every rank in ``ranks`` -- a mix of loaded
        (already-cached) and freshly generated arrays.
    """
    ranks = sorted({int(r) for r in ranks})
    if not ranks:
        return {}
    if not all(1 <= r <= MAX_ACTIVATION_RANK for r in ranks):
        raise ValueError(f'ranks must be in 1..{MAX_ACTIVATION_RANK}; got {ranks}.')

    n_images = len(images)
    result = {}
    missing = []
    for r in ranks:
        path = rank_file_path(model_path, split, r)
        if os.path.exists(path):
            cached = np.load(path)
            if cached.shape[0] != n_images:
                raise ValueError(
                    f'{description} cache at {path} holds {cached.shape[0]} maps but '
                    f'{n_images} images were given. The cache belongs to a different '
                    f'split; delete it or point at the split that wrote it.')
            result[r] = cached.astype('float32')
        else:
            missing.append(r)

    if not missing:
        return result

    # generate_activation_map extracts ranks 1..top_features in one pass (it cannot skip
    # ahead to a single rank), so covering every missing rank costs exactly one pass at
    # the highest one -- generating unrequested lower ranks along the way is unavoidable,
    # but they are used only to reach the requested ranks and are not written to disk.
    top_features = max(missing)
    os.makedirs(os.path.dirname(rank_file_path(model_path, split, top_features)), exist_ok=True)
    per_rank_maps = {r: [] for r in missing}
    feature_name_rows = []
    for i, image in enumerate(tqdm(images, desc=description)):
        maps, feature_names = saliency_map_generator.generate_activation_map(
            image, image_features[i], medians, int(predicted_labels[i]), top_features)
        for r in missing:
            per_rank_maps[r].append(np.asarray(maps[r - 1], dtype='float32'))
        feature_name_rows.append(feature_names)

    for r in missing:
        arr = np.stack(per_rank_maps[r]).astype('float32')
        # Voxel-based extraction leaves NaN where a feature is undefined for the local
        # neighbourhood (the same 0/0 class of failure guarded in feature generation). A
        # NaN sorts unpredictably in the selection ranking and would silently change how
        # many pixels each condition retains, so undefined is folded into unattributed.
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        path = rank_file_path(model_path, split, r)
        # Several processes can reach a missing cache together (the strategy drivers run
        # concurrently against one archive). Writing through a per-process temporary and
        # renaming makes the loser of that race overwrite with identical content instead
        # of leaving a half-written file for the others to read.
        temp_path = f'{path}.{os.getpid()}.tmp.npy'
        np.save(temp_path, arr)
        os.replace(temp_path, path)
        result[r] = arr

    csv_path = f'{model_path}/maps/{split}_activation_top_features.csv'
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f, delimiter=';')
        writer.writerow(['ImageId'] + [f'Top{i + 1}' for i in range(top_features)])
        for i, names in enumerate(feature_name_rows):
            image_id = ids[i] if ids is not None else i
            writer.writerow([image_id] + names)

    return result
