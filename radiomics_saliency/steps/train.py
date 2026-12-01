"""Step 2: model training.

Thin wrapper over ``radiomics_saliency.training.train_and_evaluate_model``, which already
owns both feature caching and the training loop (``ModelTrainer``) -- see that module's
docstring for the cache-file contract (``features_cache.pt``/``test_features_cache.pt``/
``mean_cache.pt``/``std_cache.pt``, all-or-nothing existence check). Left untouched by this
refactor; only its call site moves here so the pipeline driver's step list reads uniformly.
"""
from radiomics_saliency.training import base_seed_key, train_and_evaluate_model


def run(images, labels, indices_train, indices_dev, test_images, test_labels,
        device, model_path, extraction_parameters, unique_labels, *,
        skip_training: bool, model_type_name: str,
        feature_count=None, masks=None, test_masks=None, train_attempt=0, groups=None, fold_seed=0):
    """Returns (model, model_trainer, features, test_features, m, s), same as
    train_and_evaluate_model. The base model is seeded from '<dataset>/<split>'."""
    return train_and_evaluate_model(
        images, labels, indices_train, indices_dev, test_images, test_labels,
        extraction_parameters, device, model_path, feature_count, unique_labels,
        skip_training, model_type_name, masks=masks, test_masks=test_masks,
        seed_key=base_seed_key(model_path), attempt=train_attempt, groups=groups, fold_seed=fold_seed)
