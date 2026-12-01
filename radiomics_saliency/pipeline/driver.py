"""Compose the 7 steps into the full pipeline (``run_pipeline``, replacing the old
monolithic ``experiment.run_experiment``) or run just one against an existing
``model_path`` (``run_single_step``, backing the CLI's ``--step`` flag).

This module owns every cross-step decision that the individual step files must not make
themselves, per the "method agnostic" design: which explanation source (saliency vs a
specific RFAM rank) ROAR/KAR ranks on, which RFAM ranks each split actually needs, and
the skip-flag -> which-steps-run logic that used to be a chain of early returns inside
``run_experiment``.
"""
import os

import numpy as np
import pandas as pd

from radiomics_saliency.pipeline import router
from radiomics_saliency.steps import features as features_step
from radiomics_saliency.steps import occlusion as occlusion_step
from radiomics_saliency import config
from radiomics_saliency.steps import randomization as randomization_step
from radiomics_saliency.steps import rfam as rfam_step
from radiomics_saliency.steps import saliency as saliency_step
from radiomics_saliency.engines.rfam_engine import EXTRA_SELECTIONS, check_rank_cache, parse_activation_rank
from radiomics_saliency.steps.roar_kar_core import VALID_ROAR_SIGNS
from radiomics_saliency.steps.saliency import _load_cached_saliency_maps


def _validate_square(images, test_images):
    # The texture-matrix and saliency-map routines key every column dimension off a
    # single width and several Rust routines assume height == width; non-square images
    # would silently mis-shape or panic deep in the extension. Fail loudly and early.
    for name, batch in (('train/dev', images), ('test', test_images)):
        if batch.shape[1] != batch.shape[2]:
            raise ValueError(
                f'{name} images must be square (height == width); got '
                f'{batch.shape[1]}x{batch.shape[2]}. The radiomics pipeline is square-only.')


def _ranking_source(model_path, roar_map, activation_rank, saliency_maps, rfam_maps):
    """Decide which explanation array ROAR/KAR ranks on. This is the ONLY place the
    saliency-vs-RFAM branch is made -- roar_kar_core.py never sees it."""
    if roar_map == 'occlusion':
        # Read from the caches written by --step occlusion (never computed in a ROAR run).
        return {s: occlusion_step.cache_path(model_path, s) for s in ('train', 'dev', 'test')}, None
    if roar_map == 'saliency':
        paths = {s: f'{model_path}/maps/{s}_saliency_raw.npy' for s in ('train', 'dev', 'test')}
        maps = {'train': saliency_maps[0], 'dev': saliency_maps[1], 'test': saliency_maps[2]}
        return paths, maps
    paths = {s: rfam_step.rank_file_path(model_path, s, activation_rank) for s in ('train', 'dev', 'test')}
    maps = {
        'train': rfam_maps['train'].get(activation_rank),
        'dev': rfam_maps['dev'].get(activation_rank),
        'test': rfam_maps['test'].get(activation_rank),
    }
    return paths, maps


def _resolve_random_weights(model_path):
    """Sets config.random_weights_seed for this split (None unless --randomize-weights) before
    any map is written or read, so the saliency meta stamp and its check see the split's seed."""
    config.random_weights_seed = randomization_step.weight_seed(model_path)
    return config.random_weights_seed


def run_pipeline(images: np.ndarray, labels: np.ndarray, indices_train: np.ndarray,
                 indices_dev: np.ndarray, test_images: np.ndarray, test_labels: np.ndarray,
                 device, model_path: str, **kwargs):
    """Same signature and behavior as the old experiment.run_experiment."""
    _validate_square(images, test_images)
    image_max_width = images.shape[1]

    test_ids = kwargs.pop('test_ids', None)
    groups = kwargs.pop('groups', None)
    run_saliency = kwargs.pop('run_saliency', True)
    run_roar = kwargs.pop('run_roar', True)
    roar_sign = kwargs.pop('roar_sign', 'postop')
    if roar_sign not in VALID_ROAR_SIGNS:
        raise ValueError(
            f"roar_sign must be one of {', '.join(VALID_ROAR_SIGNS)}; got '{roar_sign}'.")
    roar_percent = float(kwargs.pop('roar_percent', 30))
    if not 0 < roar_percent <= 100:
        raise ValueError(f'roar_percent must be in (0, 100]; got {roar_percent}.')
    roar_invert = bool(kwargs.pop('roar_invert', False))
    roar_map = kwargs.pop('roar_map', 'saliency')
    if roar_map not in ('saliency', 'activation', 'occlusion'):
        raise ValueError(f"roar_map must be 'saliency', 'activation' or 'occlusion'; got '{roar_map}'.")
    activation_rank = parse_activation_rank(kwargs.pop('activation_rank', 1))
    random_seed = int(kwargs.pop('random_seed', 0))
    # Re-run number of whatever this invocation trains (the base model, or in ROAR-only
    # mode the one retrain); part of that training's seed, see training.training_seed.
    train_attempt = int(kwargs.pop('train_attempt', 0))
    run_metrics = kwargs.pop('run_metrics', True)
    # ROAR-only mode: re-run just the remove-and-retrain step on top of an existing run.
    # The base model is loaded from its cached weights and the ranking maps from their
    # cache, so nothing about the explanations is recomputed; only retraining runs.
    roar_only = kwargs.pop('roar_only', False)
    if roar_only:
        run_roar = True
        run_saliency = False
        run_metrics = False

    extraction_parameters = features_step.build_extraction_parameters(image_max_width)
    unique_labels = np.unique(np.concatenate([
        np.asarray(labels).reshape(-1), np.asarray(test_labels).reshape(-1)]))

    # Step 2: train the base model (or reuse the cached one in ROAR-only mode).
    skip_base_training = bool(kwargs['skip_training']) or roar_only
    random_seed_weights = _resolve_random_weights(model_path)
    if random_seed_weights is not None and not (skip_base_training and roar_map == 'saliency' and not run_metrics):
        raise ValueError('--randomize-weights builds SRFAMap maps from a trained model and ranks KAR/ROAR '
                         'on them: it needs the cached model (--skiptraining or --roar-only), '
                         '--roar-map saliency and --skip-metrics; it never trains.')
    if roar_only:
        base_weights_path = f'{model_path}/weights.pth'
        if not os.path.exists(base_weights_path):
            raise FileNotFoundError(
                f'ROAR-only mode needs the base model from a previous run, but '
                f'{base_weights_path} does not exist. Run the full pipeline once first.')
        print('ROAR-only mode: loading the cached base model instead of retraining it...')
    else:
        print('Training initial model...')
    model, model_trainer, model_features, test_features, m, s = router.dispatch(
        'train', images=images, labels=labels, indices_train=indices_train,
        indices_dev=indices_dev, test_images=test_images, test_labels=test_labels,
        device=device, model_path=model_path, extraction_parameters=extraction_parameters,
        unique_labels=unique_labels, skip_training=skip_base_training,
        model_type_name=kwargs['model_type_name'], train_attempt=train_attempt,
        groups=groups, fold_seed=random_seed)
    feature_count = model_features.shape[1]
    # A model trained on folds has the winner's rows, not the ones this call passed in.
    indices_train, indices_dev = model_trainer.train_indices, model_trainer.val_indices

    if not (run_saliency or run_roar or run_metrics):
        print('Skipping saliency generation, ROAR, and metrics steps as requested.')
        return

    # An activation-map ROAR run never reads or computes a saliency map. Loading the
    # cache anyway would make a ~120MB file a hard requirement for a run that does not
    # use it, and building the Expected-Gradients pool would extract texture matrices
    # for nothing.
    needs_saliency_maps = run_saliency or run_metrics or (run_roar and roar_map == 'saliency')
    computes_attributions = run_saliency or run_metrics

    saliency_map_generator = saliency_step.build_generator(
        model, extraction_parameters, m, s, device, images[indices_train],
        computes_attributions=computes_attributions, labels_train=labels[indices_train], **kwargs)

    predicted_labels_train, _, _ = model_trainer.eval_model_by_indices(indices_train)
    predicted_labels_dev, _, _ = model_trainer.eval_model_by_indices(indices_dev)
    predicted_labels_test, _, _ = model_trainer.eval_test_model()
    if random_seed_weights is not None and run_saliency:
        # after the trained model's predictions: the random model explains the trained labels
        randomization_step.apply_random_weights(model, model_trainer, model_path, random_seed_weights)

    # Per-feature medians of the standardised training features. RFAM generation and
    # the metrics step both need them, so they are computed once here.
    medians, _ = model_features[indices_train].median(dim=0)

    train_maps, dev_maps, test_maps = saliency_step.run(
        images[indices_train], images[indices_dev], test_images,
        predicted_labels_train, predicted_labels_dev, predicted_labels_test,
        saliency_map_generator, model_path,
        run_saliency=run_saliency, needs_saliency_maps=needs_saliency_maps,
        skip_reason=(f'Skipping saliency maps entirely: ROAR ranks the {roar_map} maps '
                    f'and the metrics step is off.'),
        **kwargs)

    if not (run_roar or run_metrics):
        print('Skipping ROAR and metrics steps as requested.')
        return

    # Step 4: RFAM. Train/dev are only needed when ROAR/KAR ranks on activation maps;
    # test is needed for that AND for metrics (which always wants ranks 1..3).
    wants_activation_ranking = run_roar and roar_map == 'activation'
    ranks_train = {activation_rank} if wants_activation_ranking else set()
    ranks_dev = {activation_rank} if wants_activation_ranking else set()
    ranks_test = (({activation_rank} if wants_activation_ranking else set())
                 | ({1, 2, 3} if run_metrics else set()))
    rfam_maps = router.dispatch(
        'rfam', images_train=images[indices_train], images_dev=images[indices_dev],
        images_test=test_images, features_train=model_features[indices_train],
        features_dev=model_features[indices_dev], features_test=test_features,
        predicted_labels_train=predicted_labels_train, predicted_labels_dev=predicted_labels_dev,
        predicted_labels_test=predicted_labels_test, medians=medians,
        saliency_map_generator=saliency_map_generator, model_path=model_path,
        ranks_train=ranks_train, ranks_dev=ranks_dev, ranks_test=ranks_test, ids_test=test_ids)

    if not run_roar:
        print('Skipping ROAR (remove-and-retrain) step.')
    else:
        ranking_map_paths, ranking_maps = _ranking_source(
            model_path, roar_map, activation_rank,
            (train_maps, dev_maps, test_maps), rfam_maps)
        router.dispatch(
            'kar' if roar_invert else 'roar',
            images=images, labels=labels, indices_train=indices_train,
            indices_dev=indices_dev, test_images=test_images, test_labels=test_labels,
            device=device, model_path=model_path, extraction_parameters=extraction_parameters,
            unique_labels=unique_labels, feature_count=feature_count,
            ranking_map_paths=ranking_map_paths, ranking_maps=ranking_maps,
            roar_sign=roar_sign, roar_percent=roar_percent, roar_invert=roar_invert,
            roar_map=roar_map, activation_rank=activation_rank, random_seed=random_seed,
            skip_training=kwargs['skip_training'], model_type_name=kwargs['model_type_name'],
            roar_only=roar_only, train_attempt=train_attempt, groups=groups,
            predicted_labels={'train': predicted_labels_train, 'dev': predicted_labels_dev,
                              'test': predicted_labels_test})

    if not run_metrics:
        print('Skipping activation map, visualization, and metrics steps.')
        return

    router.dispatch(
        'metrics', test_images=test_images, test_labels=test_labels, test_ids=test_ids,
        test_saliency_maps=test_maps, rfam_test_maps=rfam_maps['test'],
        predicted_labels_test=predicted_labels_test, test_features=test_features,
        medians=medians, saliency_map_generator=saliency_map_generator,
        extraction_parameters=extraction_parameters, model_path=model_path)
    # The 'metrics' step scores the RFAMs only since 2026-11-08; the SRFAMap gets its own file.
    router.dispatch(
        'metrics_srfamap', test_images=test_images, test_ids=test_ids, test_saliency_maps=test_maps,
        predicted_labels_test=predicted_labels_test, saliency_map_generator=saliency_map_generator,
        model_path=model_path)


def run_single_step(step_name: str, images: np.ndarray, labels: np.ndarray,
                    indices_train: np.ndarray, indices_dev: np.ndarray,
                    test_images: np.ndarray, test_labels: np.ndarray, device,
                    model_path: str, **kwargs):
    """Run just one named step against an existing model_path, loading whatever that
    step needs from disk/cache instead of recomputing the earlier steps. Backs
    `--step <name>`.

    Every step except 'features'/'train' needs an already-trained base model at
    model_path (weights.pth + feature caches) -- it is loaded with skip_training=True,
    never retrained, regardless of the caller's --skiptraining flag.
    """
    _validate_square(images, test_images)
    groups = kwargs.pop('groups', None)
    extraction_parameters = features_step.build_extraction_parameters(images.shape[1])
    if step_name == 'features':
        return extraction_parameters

    unique_labels = np.unique(np.concatenate([
        np.asarray(labels).reshape(-1), np.asarray(test_labels).reshape(-1)]))

    if step_name == 'train':
        return router.dispatch(
            'train', images=images, labels=labels, indices_train=indices_train,
            indices_dev=indices_dev, test_images=test_images, test_labels=test_labels,
            device=device, model_path=model_path, extraction_parameters=extraction_parameters,
            unique_labels=unique_labels, skip_training=bool(kwargs.get('skip_training', False)),
            model_type_name=kwargs['model_type_name'],
            train_attempt=int(kwargs.get('train_attempt', 0)),
            groups=groups, fold_seed=int(kwargs.get('random_seed', 0)))

    random_seed_weights = _resolve_random_weights(model_path)
    if random_seed_weights is not None and step_name != 'saliency':
        # the RFAM, occlusion and metrics caches carry no random-weight stamp, and the
        # randomization step compares against the trained maps
        raise ValueError(f'--randomize-weights runs with --step saliency only; got --step {step_name}.')
    model, model_trainer, model_features, test_features, m, s = router.dispatch(
        'train', images=images, labels=labels, indices_train=indices_train,
        indices_dev=indices_dev, test_images=test_images, test_labels=test_labels,
        device=device, model_path=model_path, extraction_parameters=extraction_parameters,
        unique_labels=unique_labels, skip_training=True,
        model_type_name=kwargs['model_type_name'])
    feature_count = model_features.shape[1]
    # A model trained on folds has the winner's rows, not the ones this call passed in.
    indices_train, indices_dev = model_trainer.train_indices, model_trainer.val_indices
    predicted_labels_train, _, _ = model_trainer.eval_model_by_indices(indices_train)
    predicted_labels_dev, _, _ = model_trainer.eval_model_by_indices(indices_dev)
    predicted_labels_test, _, _ = model_trainer.eval_test_model()
    if step_name == 'predict':
        # The base model's per-image test predictions (test.json keeps only the totals), so
        # subgroups of the test set -- e.g. the two hospitals of the TB data -- can be scored
        # separately. ImageId is the image's index in the full dataset (as in the metrics).
        ids = kwargs.get('test_ids')
        rows = pd.DataFrame({'ImageId': np.arange(len(test_labels)) if ids is None else np.asarray(ids),
                             'label': np.asarray(test_labels).reshape(-1),
                             'predicted': np.asarray(predicted_labels_test).reshape(-1)})
        rows.to_csv(f'{model_path}/test_predictions.csv', index=False)
        print(f'wrote {model_path}/test_predictions.csv ({len(rows)} test images)')
        return rows
    if random_seed_weights is not None:
        # after the trained model's predictions: the random model explains the trained labels
        randomization_step.apply_random_weights(model, model_trainer, model_path, random_seed_weights)
    medians, _ = model_features[indices_train].median(dim=0)
    saliency_map_generator = saliency_step.build_generator(
        model, extraction_parameters, m, s, device, images[indices_train],
        computes_attributions=(step_name in ('saliency', 'rfam', 'metrics', 'randomization')),
        labels_train=labels[indices_train], **kwargs)

    if step_name == 'randomization':
        return router.dispatch(
            'randomization', images_test=test_images, predicted_labels_test=predicted_labels_test,
            saliency_map_generator=saliency_map_generator, model_trainer=model_trainer, model_path=model_path,
            randomization_seed=kwargs.get('randomization_seed', 0), randomization_dir=kwargs.get('randomization_dir'),
            saliency_batch_size=kwargs.get('saliency_batch_size', 4),
            saliency_n_steps=kwargs.get('saliency_n_steps', 32))

    if step_name == 'occlusion':
        return router.dispatch(
            'occlusion', images_train=images[indices_train], images_dev=images[indices_dev],
            images_test=test_images, predicted_labels_train=predicted_labels_train,
            predicted_labels_dev=predicted_labels_dev, predicted_labels_test=predicted_labels_test,
            saliency_map_generator=saliency_map_generator, model_path=model_path,
            occlusion_patch=kwargs.get('occlusion_patch', 0), occlusion_stride=kwargs.get('occlusion_stride', 0),
            occlusion_workers=kwargs.get('occlusion_workers', 8),
            regenerate_occlusion=bool(kwargs.get('regenerate_saliency', False)))

    if step_name == 'saliency':
        # The CLI's common kwargs carry run_saliency (from --skip-saliency-generation);
        # this step always generates, so drop it rather than pass the keyword twice.
        step_kwargs = {k: v for k, v in kwargs.items() if k not in ('run_saliency', 'needs_saliency_maps')}
        return router.dispatch(
            'saliency', images_train=images[indices_train], images_dev=images[indices_dev],
            images_test=test_images, predicted_labels_train=predicted_labels_train,
            predicted_labels_dev=predicted_labels_dev, predicted_labels_test=predicted_labels_test,
            saliency_map_generator=saliency_map_generator, model_path=model_path,
            run_saliency=True, needs_saliency_maps=True, **step_kwargs)

    if step_name == 'rfam':
        # A rank: train/dev of that rank and test ranks 1-3 (the metrics want them). A
        # control feature: train/dev/test of the controls only (one pass builds both),
        # so a run of the controls never needs or rebuilds the ranks' caches.
        rank = parse_activation_rank(kwargs.get('activation_rank', 1))
        ranks_test = {rank} if rank in EXTRA_SELECTIONS else {1, 2, 3}
        return router.dispatch(
            'rfam', images_train=images[indices_train], images_dev=images[indices_dev],
            images_test=test_images, features_train=model_features[indices_train],
            features_dev=model_features[indices_dev], features_test=test_features,
            predicted_labels_train=predicted_labels_train, predicted_labels_dev=predicted_labels_dev,
            predicted_labels_test=predicted_labels_test, medians=medians,
            saliency_map_generator=saliency_map_generator, model_path=model_path,
            ranks_train={rank}, ranks_dev={rank}, ranks_test=ranks_test,
            ids_test=kwargs.get('test_ids'))

    if step_name == 'metrics':
        # --activation-rank neg/zero: metrics of that control feature's RFAM only
        # (faithfulness_<variant>_<control>.csv); otherwise AMM1-3 (faithfulness_<variant>.csv).
        control = parse_activation_rank(kwargs.get('activation_rank', 1))
        if control in EXTRA_SELECTIONS:
            control_test_maps = router.dispatch(
                'rfam', images_train=images[indices_train], images_dev=images[indices_dev],
                images_test=test_images, features_train=model_features[indices_train],
                features_dev=model_features[indices_dev], features_test=test_features,
                predicted_labels_train=predicted_labels_train, predicted_labels_dev=predicted_labels_dev,
                predicted_labels_test=predicted_labels_test, medians=medians,
                saliency_map_generator=saliency_map_generator, model_path=model_path,
                ranks_train=set(), ranks_dev=set(), ranks_test={control},
                ids_test=kwargs.get('test_ids'))['test']
            return router.dispatch(
                'metrics', test_images=test_images, test_labels=test_labels,
                test_ids=kwargs.get('test_ids'), test_saliency_maps=None,
                rfam_test_maps=control_test_maps, predicted_labels_test=predicted_labels_test,
                test_features=test_features, medians=medians,
                saliency_map_generator=saliency_map_generator,
                extraction_parameters=extraction_parameters, model_path=model_path,
                selections=(control,))
        if kwargs.get('srfamap_metrics_only', False):
            return router.dispatch(
                'metrics_srfamap', test_images=test_images, test_ids=kwargs.get('test_ids'),
                test_saliency_maps=_load_cached_saliency_maps(
                    f'{model_path}/maps/test_saliency_raw.npy', 'Test saliency maps'),
                predicted_labels_test=predicted_labels_test,
                saliency_map_generator=saliency_map_generator, model_path=model_path)
        rfam_test_maps = router.dispatch(
            'rfam', images_train=images[indices_train], images_dev=images[indices_dev],
            images_test=test_images, features_train=model_features[indices_train],
            features_dev=model_features[indices_dev], features_test=test_features,
            predicted_labels_train=predicted_labels_train, predicted_labels_dev=predicted_labels_dev,
            predicted_labels_test=predicted_labels_test, medians=medians,
            saliency_map_generator=saliency_map_generator, model_path=model_path,
            ranks_train=set(), ranks_dev=set(), ranks_test={1, 2, 3},
            ids_test=kwargs.get('test_ids'))['test']
        # RFAM ranks 1-3 only (2026-11-08); the SRFAMap's metrics are their own job
        # (--srfamap-metrics-only, faithfulness_smm.csv).
        return router.dispatch(
            'metrics', test_images=test_images, test_labels=test_labels,
            test_ids=kwargs.get('test_ids'), test_saliency_maps=None,
            rfam_test_maps=rfam_test_maps, predicted_labels_test=predicted_labels_test,
            test_features=test_features, medians=medians,
            saliency_map_generator=saliency_map_generator,
            extraction_parameters=extraction_parameters, model_path=model_path)

    if step_name in ('roar', 'kar'):
        # The step NAME decides the direction (roar.py/kar.py force roar_invert
        # themselves); --roar-invert has no effect here and is not read below, so warn
        # if the caller passed one that disagrees with the step they asked for.
        wants_invert = step_name == 'kar'
        if bool(kwargs.get('roar_invert', False)) != wants_invert:
            print(f"NOTE: --step {step_name} always runs in "
                  f"{'keep-and-retrain' if wants_invert else 'remove-and-retrain'} "
                  f"direction; the --roar-invert flag is ignored in single-step mode.")
        roar_map = kwargs.get('roar_map', 'saliency')
        activation_rank = parse_activation_rank(kwargs.get('activation_rank', 1))
        if roar_map == 'saliency':
            ranking_map_paths = {s: f'{model_path}/maps/{s}_saliency_raw.npy' for s in ('train', 'dev', 'test')}
        elif roar_map == 'occlusion':
            ranking_map_paths = {s: occlusion_step.cache_path(model_path, s) for s in ('train', 'dev', 'test')}
        else:
            ranking_map_paths = {s: rfam_step.rank_file_path(model_path, s, activation_rank)
                                 for s in ('train', 'dev', 'test')}
            for path in ranking_map_paths.values():
                if os.path.exists(path):
                    check_rank_cache(path)
        return router.dispatch(
            step_name, images=images, labels=labels, indices_train=indices_train,
            indices_dev=indices_dev, test_images=test_images, test_labels=test_labels,
            device=device, model_path=model_path, extraction_parameters=extraction_parameters,
            unique_labels=unique_labels, feature_count=feature_count,
            ranking_map_paths=ranking_map_paths,
            roar_sign=kwargs.get('roar_sign', 'postop'), roar_percent=float(kwargs.get('roar_percent', 30)),
            roar_map=roar_map, activation_rank=activation_rank,
            random_seed=int(kwargs.get('random_seed', 0)), skip_training=True,
            model_type_name=kwargs['model_type_name'], roar_only=True,
            train_attempt=int(kwargs.get('train_attempt', 0)), groups=groups,
            predicted_labels={'train': predicted_labels_train, 'dev': predicted_labels_dev,
                              'test': predicted_labels_test})

    raise ValueError(f"Unhandled step '{step_name}' in run_single_step.")
