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
import time

import numpy as np
from tqdm import tqdm

from radiomics_saliency import config
from radiomics_saliency.engines.saliency_engine import FEATURE_SELECTIONS, SaliencyMapGenerator
from radiomics_saliency.timing import report

# Highest feature rank an activation map may be built for. The metrics step wants the
# top 3, so 3 is the ceiling; a ROAR/KAR run generates only as many ranks as it actually
# needs -- but generating rank k always costs re-extracting ranks 1..k in one pass (the
# underlying IG-then-voxel-extraction primitive has no way to skip ahead to a single
# rank), so a run asking for the union of what ROAR and metrics need is the efficient
# shape: one pass up to the highest requested rank, not one pass per rank.
MAX_ACTIVATION_RANK = 3

# Besides ranks 1..3, two control features (2026-10-09 follow-up experiment): 'neg', the
# most negatively attributed feature, and 'zero', the least valuable one (smallest
# |attribution|); see saliency_engine.select_feature_indices. Both are built together in
# one pass and never with the ranks, so asking for them never rebuilds ranks 1-3.
EXTRA_SELECTIONS = FEATURE_SELECTIONS


def parse_activation_rank(value):
    """An RFAM selection key from the CLI/config: 1..MAX_ACTIVATION_RANK as an int, or one
    of EXTRA_SELECTIONS as a string."""
    if isinstance(value, str) and value in EXTRA_SELECTIONS:
        return value
    try:
        rank = int(value)
    except (TypeError, ValueError):
        rank = None
    if rank is None or not 1 <= rank <= MAX_ACTIVATION_RANK:
        raise ValueError(f'activation_rank must be in 1..{MAX_ACTIVATION_RANK} or one of '
                         f'{", ".join(EXTRA_SELECTIONS)}; got {value!r}.')
    return rank


def selection_label(selection) -> str:
    """'rank1'..'rank3', 'neg', 'zero' -- the selection's part of every file name."""
    return selection if selection in EXTRA_SELECTIONS else f'rank{int(selection)}'


def configure(method=None, backend=None, bin_width=None, kernel_radius=None, median_threshold=None,
              patch_size=None, min_roi_fraction=None):
    """Set the RFAM variant from command-line options; an option left as None keeps
    config.py's value. Rejects combinations that would silently not mean what they say."""
    for attribute, value in [('activation_method', method), ('activation_backend', backend),
                             ('activation_bin_width', bin_width), ('activation_kernel_radius', kernel_radius),
                             ('activation_median_threshold', median_threshold),
                             ('vuong_patch_size', patch_size), ('vuong_min_roi_fraction', min_roi_fraction)]:
        if value is not None:
            setattr(config, attribute, value)
    if config.activation_method not in ('sliding', 'vuong'):
        raise ValueError(f'unknown activation_method {config.activation_method!r}')
    if config.activation_backend not in ('radiomics_rs', 'pyradiomics'):
        raise ValueError(f'unknown activation_backend {config.activation_backend!r}')
    if config.activation_method == 'vuong':
        ignored = [name for name, value in [('backend', backend), ('bin_width', bin_width),
                                             ('kernel_radius', kernel_radius)] if value is not None]
        if ignored:
            raise ValueError(f"Vuong RFAMs use the classifier's levels and definitions and fixed "
                             f'patches; {", ".join(ignored)} would be ignored -- drop them.')
        if config.vuong_patch_size < 1 or not 0 <= config.vuong_min_roi_fraction <= 1:
            raise ValueError('vuong_patch_size must be >= 1 and vuong_min_roi_fraction in [0, 1]')
    elif patch_size is not None or min_roi_fraction is not None:
        raise ValueError('vuong_patch_size / vuong_min_roi_fraction apply only to activation_method vuong')


def _variant_parts():
    """(core label, binary) of the configured RFAM variant; core is '' for the
    PyRadiomics sliding-window maps at the settings every archive before 2026-10-03 used
    (binWidth 5, kernel radius 3)."""
    if config.activation_method == 'vuong':
        fraction = '' if abs(config.vuong_min_roi_fraction - 1 / 3) < 1e-12 else f'_f{config.vuong_min_roi_fraction:g}'
        return f'vuong_p{config.vuong_patch_size}{fraction}', True
    if config.activation_method != 'sliding':
        raise ValueError(f'unknown activation_method {config.activation_method!r}')
    backend = 'pyrad' if config.activation_backend == 'pyradiomics' else 'rs'
    legacy = (backend == 'pyrad' and config.activation_bin_width == 5 and config.activation_kernel_radius == 3)
    core = '' if legacy else f'{backend}_bw{config.activation_bin_width:g}_r{config.activation_kernel_radius}'
    return core, bool(config.activation_median_threshold)


def rfam_variant() -> str:
    """Short label of how RFAMs are built (config.activation_*, vuong_*), shared by every
    name that depends on it -- map caches, ROAR/KAR result directories, metrics outputs --
    so results of different RFAM variants never overwrite or masquerade as each other:
    'rs_bw1_r3' (sliding window, radiomics_rs, binWidth 1, radius 3), 'rs_bw1_r3_bin'
    (the same, median-thresholded), 'vuong_p7' (Vuong patches of 7, always binary), and ''
    for the legacy PyRadiomics maps, so existing result trees keep their names."""
    core, binary = _variant_parts()
    if config.activation_method == 'vuong' or not binary:
        return core
    return f'{core}_bin' if core else 'bin'


def rank_file_path(model_path: str, split: str, rank: int) -> str:
    """The one place this naming formula is written. ``steps/rfam.py`` (which writes
    these files) and ``steps/roar_kar_core.py`` (which reads one, when ranking on
    activation maps) both call this instead of hand-building the string, so generator
    and consumer can never drift apart.

    The name encodes the RFAM variant (``rfam_variant``), so changing any RFAM setting
    never picks up a cache built another way; legacy PyRadiomics maps keep their original
    name. ``rank`` is any selection key (``parse_activation_rank``): the control features
    are ``{split}_activation_neg...`` / ``{split}_activation_zero...``."""
    core, binary = _variant_parts()
    tag = f'_{core}' if core else ''
    kind = 'binary' if binary else 'raw'
    return f'{model_path}/maps/{split}_activation_{selection_label(parse_activation_rank(rank))}{tag}_{kind}.npy'


def generate_and_cache_activation_ranks(images, image_features, predicted_labels, medians,
                                        saliency_map_generator: SaliencyMapGenerator,
                                        model_path, split, ranks, ids=None,
                                        description="Activation maps", fill_missing_ranks=True):
    """Ensure every rank in ``ranks`` has an up-to-date cache file for this split, and
    return all of them.

    Args:
        ranks: iterable of ints in 1..MAX_ACTIVATION_RANK.
        ids: optional per-image identifiers for the companion feature-name CSV
            (``maps/{split}_activation_top_features.csv``); defaults to 0..N-1.
        fill_missing_ranks: when anything has to be generated, also generate and cache
            every other rank up to MAX_ACTIVATION_RANK that has no cache yet. Building
            rank r already computes ranks 1..r (see below), so filling them all costs one
            pass at the top rank, instead of one pass per rank when the ROAR/KAR grid
            asks for ranks 1, 2 and 3 one condition at a time (measured on liver: 220 +
            354 + 556 s of train maps per split against 556 s once). Only ``ranks`` are
            returned, so a caller does not load maps it did not ask for.

        ``ranks`` may also hold the control features EXTRA_SELECTIONS ('neg', 'zero').
        They are filled among themselves (one pass builds both) but never trigger
        ranks 1-3, and vice versa.

    Returns:
        {rank: (N, H, W) float32 array} for every rank in ``ranks`` -- a mix of loaded
        (already-cached) and freshly generated arrays.
    """
    keys = {parse_activation_rank(r) for r in ranks}
    if not keys:
        return {}
    ranks = sorted(k for k in keys if k not in EXTRA_SELECTIONS) + \
        [s for s in EXTRA_SELECTIONS if s in keys]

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
    # the highest one. With fill_missing_ranks every uncached rank up to
    # MAX_ACTIVATION_RANK rides along in that pass and is cached too; without it the
    # unrequested lower ranks computed on the way are discarded.
    requested = set(missing)
    missing_ranks = [r for r in missing if r not in EXTRA_SELECTIONS]
    missing_extra = [s for s in missing if s in EXTRA_SELECTIONS]
    if fill_missing_ranks:
        if missing_ranks:
            missing_ranks = sorted(set(missing_ranks) | {
                r for r in range(1, MAX_ACTIVATION_RANK + 1)
                if not os.path.exists(rank_file_path(model_path, split, r))})
        if missing_extra:
            missing_extra = [s for s in EXTRA_SELECTIONS
                             if s in missing_extra or not os.path.exists(rank_file_path(model_path, split, s))]
    missing = missing_ranks + missing_extra
    top_features = max(missing_ranks) if missing_ranks else 0
    # One pass covers ranks 1..top_features (the computed-on-the-way lower ranks are
    # discarded unless missing) plus the control features; position of each key in the
    # generator's output:
    selections = list(range(1, top_features + 1)) + missing_extra
    position = {s: i for i, s in enumerate(selections)}
    os.makedirs(os.path.dirname(rank_file_path(model_path, split, missing[0])), exist_ok=True)
    per_rank_maps = {r: [] for r in missing}
    feature_name_rows = []
    started = time.perf_counter()
    for i, image in enumerate(tqdm(images, desc=description)):
        if missing_extra:
            maps, feature_names = saliency_map_generator.generate_activation_map(
                image, image_features[i], medians, int(predicted_labels[i]), selections=selections)
        else:
            maps, feature_names = saliency_map_generator.generate_activation_map(
                image, image_features[i], medians, int(predicted_labels[i]), top_features)
        for r in missing:
            per_rank_maps[r].append(np.asarray(maps[position[r]], dtype='float32'))
        feature_name_rows.append(feature_names)
    report(f'rfam maps {split}', time.perf_counter() - started,
           f'{n_images} images, ranks {missing}, {rfam_variant() or "legacy pyradiomics"}')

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
        if r in requested:
            result[r] = arr

    # Feature names per image: ranks in the Top-N table as always; the control features
    # in a table of their own, so building them never overwrites the ranks' table.
    tables = []
    if top_features:
        tables.append((f'{model_path}/maps/{split}_activation_top_features.csv',
                       [f'Top{r}' for r in range(1, top_features + 1)],
                       [position[r] for r in range(1, top_features + 1)]))
    if missing_extra:
        tables.append((f'{model_path}/maps/{split}_activation_control_features.csv',
                       [s.capitalize() for s in missing_extra], [position[s] for s in missing_extra]))
    for csv_path, header, columns in tables:
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f, delimiter=';')
            writer.writerow(['ImageId'] + header)
            for i, names in enumerate(feature_name_rows):
                image_id = ids[i] if ids is not None else i
                writer.writerow([image_id] + [names[c] for c in columns])

    return result
