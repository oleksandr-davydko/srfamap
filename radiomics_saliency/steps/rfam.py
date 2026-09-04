"""Step 4: RFAM (radiomic feature activation map) generation.

Single unified codepath, replacing the old experiment.py's two near-duplicate RFAM
codepaths (a ROAR-ranking variant that always built all 3 ranks into one combined file,
and a metrics-only variant that rebuilt test-set ranks 1-3 again into a different legacy
filename). Both needs are now served by ``engines.rfam_engine.generate_and_cache_activation_ranks``,
called once per split with exactly the ranks that split needs.

Train/dev RFAMs are only ever needed when ROAR/KAR ranks on activation maps (metrics never
reads train/dev activation maps); test RFAMs are needed for that AND for metrics (which
always wants ranks 1..3) -- so the driver typically passes a smaller rank set for
train/dev than for test. Passing an empty set for a split skips it entirely.
"""
from radiomics_saliency.engines import rfam_engine
from radiomics_saliency.engines.rfam_engine import MAX_ACTIVATION_RANK, rank_file_path  # re-export

__all__ = ['MAX_ACTIVATION_RANK', 'rank_file_path', 'run']


def run(images_train, images_dev, images_test, features_train, features_dev, features_test,
        predicted_labels_train, predicted_labels_dev, predicted_labels_test, medians,
        saliency_map_generator, model_path, *,
        ranks_train=frozenset(), ranks_dev=frozenset(), ranks_test=frozenset(), ids_test=None):
    """Generate-or-load per-rank RFAM maps for each split independently.

    Returns {'train': {rank: array}, 'dev': {rank: array}, 'test': {rank: array}} -- a
    split's dict is empty if its rank set was empty (nothing requested it)."""
    result = {'train': {}, 'dev': {}, 'test': {}}
    if ranks_train:
        result['train'] = rfam_engine.generate_and_cache_activation_ranks(
            images_train, features_train, predicted_labels_train, medians,
            saliency_map_generator, model_path, 'train', ranks_train,
            description='Train activation maps')
    if ranks_dev:
        result['dev'] = rfam_engine.generate_and_cache_activation_ranks(
            images_dev, features_dev, predicted_labels_dev, medians,
            saliency_map_generator, model_path, 'dev', ranks_dev,
            description='Dev activation maps')
    if ranks_test:
        result['test'] = rfam_engine.generate_and_cache_activation_ranks(
            images_test, features_test, predicted_labels_test, medians,
            saliency_map_generator, model_path, 'test', ranks_test, ids=ids_test,
            description='Test activation maps')
    return result
