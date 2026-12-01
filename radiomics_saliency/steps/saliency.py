"""Step 3: SRFAMap (Integrated-Gradients saliency) map generation.

Owns building the shared ``SaliencyMapGenerator`` (used by this step and also handed to
``steps/rfam.py`` and ``steps/metrics.py`` by the pipeline driver, since RFAM generation
and faithfulness metrics need the same IG machinery) and generating-or-loading the
train/dev/test saliency maps themselves.
"""
import json
import os

import numpy as np

from radiomics_saliency.engines.saliency_engine import (SaliencyMapGenerator, check_saliency_cache,
                                                        generate_and_cache_saliency_maps, saliency_settings)
from radiomics_saliency.models import ExplanationWrapper


def build_generator(model, extraction_parameters, m, s, device, images_train, *,
                    computes_attributions: bool, labels_train=None, **kwargs):
    """Construct the SaliencyMapGenerator used across steps 3/4/5 and configure its
    Expected-Gradients baseline pool. Verbatim logic from the old experiment.py's
    step-2 prologue.

    ``computes_attributions`` (= run_saliency or run_metrics) gates building the EG pool:
    an activation-map-only ROAR run never computes an attribution, so building a ~64-image
    pool would extract texture matrices for nothing.
    """
    explanation_wrapper = ExplanationWrapper(model, extraction_parameters, m, s)
    saliency_map_generator = SaliencyMapGenerator(
        model, explanation_wrapper, extraction_parameters, device, m, s,
        attribution_mode=kwargs.get('attribution_mode', 'pairwise'),
        eg_samples=int(kwargs.get('eg_samples', 10)),
        n_steps=int(kwargs.get('saliency_n_steps', 20)),
        eg_baseline_chunk=int(kwargs.get('eg_baseline_chunk', 4)),
        eg_baseline_offset=int(kwargs.get('eg_baseline_offset', 0)),
        share_attributions=bool(kwargs.get('share_attributions', False)))
    # Baseline choice. 'eg' builds an Expected-Gradients pool from real training images;
    # 'zero' leaves the pool unset so _attribute_batch falls back to captum's default
    # all-zeros baseline. The zero texture matrix is singular -- normalized radiomic
    # features are undefined when the matrix sums to zero -- so the zero baseline can
    # yield NaN/inf attributions. It is exposed deliberately for comparison against the
    # EG pool.
    if not computes_attributions:
        print('Skipping the Expected-Gradients baseline pool: no attribution is computed '
              'in this run.')
    elif kwargs.get('ig_baseline', 'eg') == 'zero':
        print('IG baseline: zero matrix (no Expected-Gradients pool).')
    elif kwargs.get('ig_baseline', 'eg') == 'stratified':
        chosen = saliency_map_generator.set_stratified_references(images_train, labels_train)
        print(f'IG baseline: one training image per class, positions {chosen}.')
    else:
        saliency_map_generator.set_baseline_pool(
            images_train, sample_size=int(kwargs.get('eg_baseline_pool', 64)))
    saliency_map_generator.set_profiling(kwargs.get('profile_saliency', True))
    saliency_map_generator.reset_profile_stats()
    return saliency_map_generator


def summarize_completeness(records):
    """Robust summary of per-image completeness records. The mean relative error is kept
    under its original key for continuity, but it can be dominated by a single image whose
    reference g(x) - g(baseline) is near zero, so the median, upper quantiles, threshold
    shares and the absolute error are reported alongside it."""
    relative = np.array([r['relative_error'] for r in records], dtype=float)
    absolute = np.array([r['absolute_error'] for r in records], dtype=float)
    finite = relative[np.isfinite(relative)]
    stat = lambda f, a: float(f(a)) if a.size else float('nan')
    return {
        'mean_relative_completeness_error': stat(np.mean, finite),
        'median_relative_error': stat(np.median, finite),
        'p90_relative_error': stat(lambda a: np.percentile(a, 90), finite),
        'max_relative_error': stat(np.max, finite),
        'share_relative_error_above_0.1': stat(lambda a: np.mean(a > 0.1), finite),
        'share_relative_error_above_1': stat(lambda a: np.mean(a > 1.0), finite),
        'median_absolute_error': stat(np.median, absolute[np.isfinite(absolute)]),
        'non_finite_images': int(sum(not (np.isfinite(r['relative_error']) and r['attributions_finite'])
                                     for r in records)),
    }


def _load_cached_saliency_maps(cache_path: str, description: str):
    if not os.path.exists(cache_path):
        raise FileNotFoundError(
            f'{description} cache not found at {cache_path}. Run with run_saliency=True '
            f'first to generate it, or point model_path at a directory that already has it.'
        )
    # Refuses maps made before the NGTDM presence gate / packed IG, or under another
    # ig_rule, so no ROAR/KAR condition or metric is computed from stale maps.
    check_saliency_cache(cache_path)
    return np.load(cache_path)


def run(images_train, images_dev, images_test,
        predicted_labels_train, predicted_labels_dev, predicted_labels_test,
        saliency_map_generator: SaliencyMapGenerator, model_path, *,
        run_saliency: bool, needs_saliency_maps: bool, skip_reason: str = None, **kwargs):
    """Returns (train_maps, dev_maps, test_maps), each None if
    ``needs_saliency_maps`` is False (nothing downstream reads a saliency map this run)."""
    if not needs_saliency_maps:
        print(skip_reason or 'Skipping saliency maps entirely: nothing downstream needs them.')
        return None, None, None

    if not run_saliency:
        print('Skipping saliency map generation; loading cached saliency maps...')
        return (
            _load_cached_saliency_maps(f'{model_path}/maps/train_saliency_raw.npy', 'Train saliency maps'),
            _load_cached_saliency_maps(f'{model_path}/maps/dev_saliency_raw.npy', 'Dev saliency maps'),
            _load_cached_saliency_maps(f'{model_path}/maps/test_saliency_raw.npy', 'Test saliency maps'),
        )

    print('Generating saliency maps for train and dev sets...')
    train_maps = generate_and_cache_saliency_maps(
        images_train, predicted_labels_train, saliency_map_generator,
        f'{model_path}/maps/train_saliency_raw.npy', 'Train saliency maps', **kwargs)
    dev_maps = generate_and_cache_saliency_maps(
        images_dev, predicted_labels_dev, saliency_map_generator,
        f'{model_path}/maps/dev_saliency_raw.npy', 'Dev saliency maps', **kwargs)
    test_maps = generate_and_cache_saliency_maps(
        images_test, predicted_labels_test, saliency_map_generator,
        f'{model_path}/maps/test_saliency_raw.npy', 'Test saliency maps', **kwargs)

    if kwargs.get('profile_saliency', True):
        with open(f'{model_path}/saliency_profile.json', 'w') as f:
            json.dump(saliency_map_generator.get_profile_stats(), f, indent=2)

    # Completeness diagnostic: how well the attributions satisfy the IG identity
    # sum(A) == g(x) - mean_baseline g(baseline) for the configured target scalar.
    # The first ``completeness_sample`` test images are checked; ``index`` in each per-image
    # record is the position in the test set (and in test_saliency_raw.npy).
    completeness_sample = min(int(kwargs.get('completeness_sample', 16)), images_test.shape[0])
    if completeness_sample > 0:
        records = saliency_map_generator.compute_completeness(
            images_test[:completeness_sample], predicted_labels_test[:completeness_sample])
        summary = summarize_completeness(records)
        print(f'Completeness error over {completeness_sample} test images: relative median '
              f'{summary["median_relative_error"]:.4f}, mean {summary["mean_relative_completeness_error"]:.4f}, '
              f'p90 {summary["p90_relative_error"]:.4f}; absolute median {summary["median_absolute_error"]:.4g} '
              f'(mode={saliency_map_generator.attribution_mode}, n_steps={saliency_map_generator.default_n_steps}, '
              f'eg_samples={saliency_map_generator.eg_samples})')
        with open(f'{model_path}/completeness.json', 'w') as f:
            json.dump({
                **summary,
                **saliency_settings(saliency_map_generator.default_n_steps,
                                    saliency_map_generator.attribution_mode,
                                    saliency_map_generator.eg_samples,
                                    saliency_map_generator.eg_baseline_offset,
                                    saliency_map_generator.share_attributions,
                                    saliency_map_generator.ig_reference),
                'sample_size': completeness_sample,
                'per_image': records,
            }, f, indent=2)

    return train_maps, dev_maps, test_maps
