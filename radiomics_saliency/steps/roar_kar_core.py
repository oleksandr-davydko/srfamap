"""Steps 6/7 shared body: ROAR (remove-and-retrain) and KAR (keep-and-retrain).

Explanation-method agnostic: ``ranking_map_paths`` is a plain ``{'train':, 'dev':,
'test':}`` dict of ``.npy`` file paths to ``(N, H, W)`` arrays. This function never
branches on where those arrays came from -- it treats them as opaque explanation maps.
The choice of WHICH explanation method's output to point at (saliency's
``maps/{split}_saliency_raw.npy`` vs a specific RFAM rank's
``maps/{split}_activation_rank{N}_raw.npy``) is made by the pipeline driver, not here; a
future 3rd explanation method needs zero changes to this file.

``roar_map``/``activation_rank`` are still accepted, but used ONLY for labeling
(``roar_config.json``, the output directory name, and print messages) -- unchanged from
the original behavior.

ROAR (``roar_invert=False``) and KAR (``roar_invert=True``) are not separate
implementations; ``steps/roar.py`` and ``steps/kar.py`` are thin wrappers that call this
module with a fixed ``roar_invert``.
"""
import json
import os

import numpy as np
import skimage.io as skio
from skimage.color import gray2rgba

from radiomics_saliency.engines import rfam_engine
from radiomics_saliency.engines.selection import build_high_saliency_exclusion_masks, class_prior_maps
from radiomics_saliency.training import base_seed_key, check_training_rule, train_and_evaluate_model
from radiomics_saliency.visualization import prepare_images_for_serialization

# Only the modes the methodology actually reports (Radiomics-ROAR-Methodology.md
# section 4). 'abs', 'positive', 'negative', 'posplusneg', 'random-nonpositive',
# 'random-unattributed' and 'positive-minus-top' were exploratory, never part of a
# reported result, and have been removed from engines/selection.py entirely -- this list
# controls what a caller may pass in, and no longer needs to reject them by name since
# _saliency_selection_mask itself raises on an unknown sign. 'negtop' is deliberately
# excluded: it is not a standalone reported condition, only the internal counterpart
# 'both' is built from (postop(n) union negtop(n)).
VALID_ROAR_SIGNS = ('postop', 'random-control', 'least-attributed', 'both', 'class-prior')

_SIGN_DESCRIPTIONS = {
    'postop': 'highest positively attributed (ranked among positives)',
    'random-control': 'uniformly random over all non-background pixels',
    'least-attributed': 'least-attributed tissue pixels (bottom of the ranking)',
    'both': 'highest positively AND highest negatively attributed',
    'class-prior': "random tissue pixels drawn from the predicted class's average postop mask",
}


def output_dir(model_path, roar_sign, roar_percent, roar_invert, roar_map, activation_rank):
    """The one place this directory-naming formula is written.

    Every sign is suffixed, 'abs' included: sharing one directory across removal shares
    would let train_and_evaluate_model reload the first run's features_cache.pt, silently
    reporting the first result for every later share. 'saliency' stays unsuffixed in the
    map label to keep every existing result tree readable without a migration.
    """
    percent_label = f'{roar_percent:g}'.replace('.', '_')
    dir_prefix = 'keep' if roar_invert else 'retrained'
    if roar_map == 'saliency':
        map_label = ''
    elif roar_map == 'occlusion':
        map_label = 'occ_'
    else:
        # The RFAM variant (sliding/Vuong, backend, binning, ...) is part of the name, so
        # runs of different variants on one model never share a directory. Legacy
        # PyRadiomics RFAM runs have an empty variant and keep their names.
        variant = rfam_engine.rfam_variant()
        map_label = f'rfam{activation_rank}_' + (f'{variant}_' if variant else '')
    return f'{model_path}/{dir_prefix}_{map_label}{roar_sign}_p{percent_label}'


def run(images, labels, indices_train, indices_dev, test_images, test_labels,
        device, model_path, extraction_parameters, unique_labels, feature_count, *,
        ranking_map_paths: dict, ranking_maps: dict = None,
        roar_sign: str, roar_percent: float, roar_invert: bool,
        roar_map: str = 'saliency', activation_rank: int = None,
        random_seed: int = 0, skip_training: bool, model_type_name: str,
        roar_only: bool = False, train_attempt: int = 0, predicted_labels: dict = None, groups=None):
    """Remove (ROAR) or keep-only (KAR, roar_invert=True) the selected pixels and
    retrain. Returns (roar_dir, model_retrained, model_trainer_retrained).

    ``ranking_map_paths``: {'train': path, 'dev': path, 'test': path} to (N,H,W) .npy
    explanation arrays. ``ranking_maps``, if given, lets a caller that already holds
    the arrays in memory this run skip the redundant disk read for any split it
    supplies; it is a performance option only, not required for correctness.

    ``predicted_labels``: {'train', 'dev', 'test'} -> the base model's predicted class per
    image, needed only by roar_sign='class-prior' (the class whose prior each image draws
    from; the priors themselves come from the training images and their predictions).
    """
    if roar_sign not in VALID_ROAR_SIGNS:
        raise ValueError(
            f"roar_sign must be one of {', '.join(VALID_ROAR_SIGNS)}; got '{roar_sign}'.")
    if not 0 < roar_percent <= 100:
        raise ValueError(f'roar_percent must be in (0, 100]; got {roar_percent}.')
    roar_percentile = 100 - roar_percent
    if roar_only or not skip_training:
        check_training_rule(model_path)

    def _ranking(split):
        if ranking_maps is not None and ranking_maps.get(split) is not None:
            return ranking_maps[split]
        if roar_map == 'activation':
            # RFAM caches may be references into the tree's map store (config.rfam_store)
            return rfam_engine.load_rank_cache(ranking_map_paths[split])
        return np.load(ranking_map_paths[split])

    ranking_train = _ranking('train')
    ranking_dev = _ranking('dev')
    ranking_test = _ranking('test')

    roar_dir = output_dir(model_path, roar_sign, roar_percent, roar_invert, roar_map, activation_rank)
    sign_description = _SIGN_DESCRIPTIONS[roar_sign]
    map_description = {'saliency': 'saliency maps', 'occlusion': 'occlusion maps'}.get(
        roar_map, f'activation maps (RFAM rank {activation_rank})')
    if roar_invert:
        print(f'Keeping ONLY the top {roar_percent:g}% {sign_description} pixels '
              f'by {map_description} and removing everything else...')
    else:
        print(f'Removing top {roar_percent:g}% {sign_description} pixels '
              f'based on {map_description}...')

    priors = {'train': None, 'dev': None, 'test': None}
    prior_summary = None
    if roar_sign == 'class-prior':
        if predicted_labels is None:
            raise ValueError("roar_sign='class-prior' needs the base model's predicted labels.")
        predicted = {k: np.asarray(v).reshape(-1) for k, v in predicted_labels.items()}
        class_priors = class_prior_maps(ranking_train, predicted['train'], roar_percentile)
        uniform = np.ones(np.asarray(ranking_train).shape[1:], dtype='float32')
        # A class the base model never predicted on the training set has no prior; its
        # images fall back to a uniform draw (= random-control), counted in roar_config.
        priors = {k: [class_priors.get(int(c), uniform) for c in predicted[k]] for k in priors}
        os.makedirs(roar_dir, exist_ok=True)
        np.save(f'{roar_dir}/class_priors.npy', np.stack([class_priors[c] for c in sorted(class_priors)]))
        prior_summary = {
            'classes': sorted(class_priors),
            'train_images_per_class': {str(c): int((predicted['train'] == c).sum()) for c in sorted(class_priors)},
            'images_without_prior': {k: int(sum(int(c) not in class_priors for c in predicted[k])) for k in priors},
        }

    exclusion_masks = np.zeros_like(images, dtype='uint8')
    exclusion_masks[indices_train] = build_high_saliency_exclusion_masks(
        images[indices_train], ranking_train, percentile=roar_percentile,
        sign=roar_sign, invert=roar_invert, seed=random_seed, priors=priors['train'])
    exclusion_masks[indices_dev] = build_high_saliency_exclusion_masks(
        images[indices_dev], ranking_dev, percentile=roar_percentile,
        sign=roar_sign, invert=roar_invert, seed=random_seed, priors=priors['dev'])
    test_exclusion_masks = build_high_saliency_exclusion_masks(
        test_images, ranking_test, percentile=roar_percentile,
        sign=roar_sign, invert=roar_invert, seed=random_seed, priors=priors['test'])
    images_modified = images.copy()
    images_modified[exclusion_masks == 1] = 0
    test_images_modified = test_images.copy()
    test_images_modified[test_exclusion_masks == 1] = 0
    images_modified_to_save = prepare_images_for_serialization(images_modified)
    test_images_modified_to_save = prepare_images_for_serialization(test_images_modified)

    # Save modified images to disk for inspection and reproducibility
    os.makedirs(f'{roar_dir}/modified_train_dev_images', exist_ok=True)
    os.makedirs(f'{roar_dir}/modified_test_images', exist_ok=True)
    # How much of the retained set is positively attributed, and how much of the
    # positive set it covers. For an attribution-driven sign these run high; for
    # 'random-control' they should sit at the chance rate, which is precisely what
    # makes it a valid control -- so the numbers are recorded rather than assumed.
    selected_test = (test_exclusion_masks == 0) if roar_invert else (test_exclusion_masks == 1)
    positive_test = np.asarray(ranking_test) > 0
    tissue_test = np.asarray(test_images) > 0
    n_selected = int(selected_test.sum())
    n_positive = int(positive_test.sum())
    n_overlap = int((selected_test & positive_test).sum())
    n_tissue = int(tissue_test.sum())

    # Expected hit rate for a blind draw. The naive pooled ratio
    # (positives-in-tissue / tissue) is the WRONG comparison here: each image's draw
    # is sized from its own positive count, so images with denser positives supply
    # proportionally more of the draws and the pooled ratio understates the correct
    # expectation. Weight each image's positive density by the pixels it contributes.
    per_image = tuple(range(1, selected_test.ndim))
    selected_per_image = selected_test.sum(axis=per_image).astype(float)
    tissue_per_image = tissue_test.sum(axis=per_image).astype(float)
    positive_in_tissue_per_image = (positive_test & tissue_test).sum(axis=per_image).astype(float)
    density = np.divide(positive_in_tissue_per_image, tissue_per_image,
                        out=np.zeros_like(tissue_per_image), where=tissue_per_image > 0)
    total_selected = selected_per_image.sum()
    expected_if_random = (float((selected_per_image * density).sum() / total_selected)
                          if total_selected else 0.0)

    with open(f'{roar_dir}/roar_config.json', 'w') as f:
        json.dump({
            'roar_sign': roar_sign,
            'roar_percent': roar_percent,
            'roar_invert': roar_invert,
            # Which explanation the selection ranked. 'activation' maps are feature
            # VALUES, not attributions: they are non-negative for most radiomic
            # features, so the negative-side selections degenerate and the
            # positive-side ones rank over the whole tissue. Read the sign
            # diagnostics below with that in mind.
            'roar_map': roar_map,
            'activation_rank': activation_rank if roar_map == 'activation' else None,
            'map_negative_pixels': int((np.asarray(ranking_test) < 0).sum()),
            'random_seed': random_seed,
            'test_selected_pixels': n_selected,
            'test_positive_pixels': n_positive,
            'test_selected_and_positive': n_overlap,
            # Share of the retained pixels that are positively attributed.
            'frac_selected_positive': (n_overlap / n_selected) if n_selected else 0.0,
            # Share of the positive pixels that the retained set covers.
            'frac_positive_covered': (n_overlap / n_positive) if n_positive else 0.0,
            # What a blind draw would score on frac_selected_positive, weighted per
            # image by draw size. Compare frac_selected_positive against THIS, not
            # against a pooled positives/tissue ratio.
            'expected_frac_selected_positive_if_random': expected_if_random,
            'test_tissue_pixels': n_tissue,
            'percentile': roar_percentile,
            'train_dev_pixels_removed': int(exclusion_masks.sum()),
            'test_pixels_removed': int(test_exclusion_masks.sum()),
            'test_pixels_total': int(test_exclusion_masks.size),
            'class_prior': prior_summary,
        }, f, indent=2)
    np.save(f'{roar_dir}/train_dev_exclusion_masks.npy', exclusion_masks)
    np.save(f'{roar_dir}/test_exclusion_masks.npy', test_exclusion_masks)
    np.save(f'{roar_dir}/modified_train_dev_images.npy', images_modified_to_save)
    np.save(f'{roar_dir}/modified_test_images.npy', test_images_modified_to_save)
    # Also save individual PNG visualizations
    for ii in range(images_modified_to_save.shape[0]):
        img = images_modified_to_save[ii]
        img_rgba = gray2rgba(img)
        skio.imsave(f'{roar_dir}/modified_train_dev_images/{ii}_modified.png', img_rgba)
    for ii in range(test_images_modified_to_save.shape[0]):
        img = test_images_modified_to_save[ii]
        img_rgba = gray2rgba(img)
        skio.imsave(f'{roar_dir}/modified_test_images/{ii}_modified.png', img_rgba)

    print('Retraining model with modified images to assess accuracy change...')
    os.makedirs(roar_dir, exist_ok=True)
    model_retrained, model_trainer_retrained, _, _, _, _ = train_and_evaluate_model(
        images, labels, indices_train, indices_dev, test_images, test_labels,
        extraction_parameters, device, roar_dir, feature_count,
        unique_labels, False if roar_only else skip_training, model_type_name,
        masks=exclusion_masks, test_masks=test_exclusion_masks,
        # '<dataset>/<split>/<condition dir>': every condition of every split trains on
        # its own reproducible seed, distinct from the base model's.
        seed_key=f'{base_seed_key(model_path)}/{os.path.basename(roar_dir)}',
        attempt=train_attempt, groups=groups, fold_seed=random_seed,
    )

    print(f'Retrained model evaluation completed. Metrics saved to {roar_dir}.')
    return roar_dir, model_retrained, model_trainer_retrained
