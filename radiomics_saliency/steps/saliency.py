"""Step 3: SRFAMap (Integrated-Gradients saliency) map generation.

Owns building the shared ``SaliencyMapGenerator`` (used by this step and also handed to
``steps/rfam.py`` and ``steps/metrics.py`` by the pipeline driver, since RFAM generation
and faithfulness metrics need the same IG machinery) and generating-or-loading the
train/dev/test saliency maps themselves.
"""
import json
import os

import numpy as np

from radiomics_saliency.engines.saliency_engine import SaliencyMapGenerator, generate_and_cache_saliency_maps
from radiomics_saliency.models import ExplanationWrapper


def build_generator(model, extraction_parameters, m, s, device, images_train, *,
                    computes_attributions: bool, **kwargs):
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
        eg_baseline_chunk=int(kwargs.get('eg_baseline_chunk', 4)))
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
    else:
        saliency_map_generator.set_baseline_pool(
            images_train, sample_size=int(kwargs.get('eg_baseline_pool', 64)))
    saliency_map_generator.set_profiling(kwargs.get('profile_saliency', True))
    saliency_map_generator.reset_profile_stats()
    return saliency_map_generator


def _load_cached_saliency_maps(cache_path: str, description: str):
    if not os.path.exists(cache_path):
        raise FileNotFoundError(
            f'{description} cache not found at {cache_path}. Run with run_saliency=True '
            f'first to generate it, or point model_path at a directory that already has it.'
        )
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
    completeness_sample = min(int(kwargs.get('completeness_sample', 16)), images_test.shape[0])
    if completeness_sample > 0:
        completeness_error = saliency_map_generator.compute_completeness(
            images_test[:completeness_sample], predicted_labels_test[:completeness_sample])
        print(f'Mean relative completeness error: {completeness_error:.4f} '
              f'(mode={saliency_map_generator.attribution_mode}, n_steps={saliency_map_generator.default_n_steps}, '
              f'eg_samples={saliency_map_generator.eg_samples})')
        with open(f'{model_path}/completeness.json', 'w') as f:
            json.dump({
                'mean_relative_completeness_error': completeness_error,
                'attribution_mode': saliency_map_generator.attribution_mode,
                'n_steps': saliency_map_generator.default_n_steps,
                'eg_samples': saliency_map_generator.eg_samples,
                'sample_size': completeness_sample,
            }, f, indent=2)

    return train_maps, dev_maps, test_maps
