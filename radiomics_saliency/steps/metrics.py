"""Step 5: XAI faithfulness metrics + visualization.

Visualizes the test-set saliency map and the top-3 RFAM ranks as PNG overlays, then
computes faithfulness/stability/sparseness metrics (via
``SaliencyMapGenerator.compute_map_metrics``) for each RFAM rank (AMM1/2/3), writing
``faithfulness.csv`` (``faithfulness_<variant>.csv`` for any RFAM variant but the legacy
PyRadiomics one; see ``rfam_engine.rfam_variant``). The saliency map (SMM) is scored once
per split by ``run_srfamap`` (``faithfulness_smm.csv``); files written before 2026-11-08
also carry SMM columns.

Reads ``rfam_test_maps`` as a ``{rank: (N,H,W) array}`` dict (ranks 1..3 required) instead
of the old code's ``test_activation_maps[:, 0/1/2]`` slices of one combined array -- the
caller (pipeline driver) is expected to have requested ranks {1,2,3} for the test split
via ``steps/rfam.py`` whenever this step runs.
"""
import os

import numpy as np
import pandas as pd
from skimage.color import gray2rgba

from radiomics_saliency.engines import rfam_engine
from radiomics_saliency.engines.saliency_engine import SaliencyMapGenerator
from radiomics_saliency.feature_extraction import generate_features
from radiomics_saliency.timing import timed
from radiomics_saliency.visualization import blend_image_with_mask


def _standardised_features(images, extraction_parameters, saliency_map_generator):
    """Global features of ``images``, z-scored as the classifier sees them.

    ``generate_activation_map`` ranks the features with Integrated Gradients on the bare
    MLP, which was trained on features standardised with the split's training mean and
    standard deviation; the RFAM step passes such standardised features. Relative Input
    Stability must re-explain a perturbed image the same way. Until 2026-10-11 it passed the
    raw features, so the ranking -- and hence the mapped feature -- differed from the stored
    map's even on an unperturbed image, and every RFAM stability value compared maps of
    different features. The statistics are the ones the explanation wrapper already holds.
    """
    features = generate_features(images, extraction_parameters, False)
    wrapper = saliency_map_generator.wrapped_mlp
    return (features - wrapper.mean.to(features.device)) / wrapper.std.to(features.device)


def rfam_explainer(saliency_map_generator, extraction_parameters, medians, selection):
    """Relative Input Stability's re-explanation of a perturbed image with the RFAM of
    ``selection`` (rank 1-3 or a control). It must be the SAME selection as the stored map:
    until 2026-10-09 every rank was re-explained with rank 1, so AMM2/AMM3 stability
    compared the rank-2/3 map with a rank-1 map (faithfulness and sparseness never call this)."""
    def generate_activation_map_for_pertrubation(model, inputs, targets):
        # quantus hands back whatever shape compute_map_metrics passed in -- (N, 1, H, W) --
        # so drop the channel axis to get plain (N, H, W) images again.
        if inputs.ndim == 4 and inputs.shape[1] == 1:
            inputs = inputs[:, 0]
        features = _standardised_features(inputs, extraction_parameters, saliency_map_generator)
        activation_map, _ = saliency_map_generator.generate_activation_map(
            inputs[0], features[0], medians, int(targets[0]), selections=[selection])
        activation_map = np.asarray(activation_map)[0]
        # Match the (N, 1, H, W) convention compute_map_metrics passes as a_batch/x_batch,
        # so quantus's own reshape/compare logic sees consistent shapes throughout.
        return activation_map.reshape((1, 1) + activation_map.shape).astype('float64')
    return generate_activation_map_for_pertrubation


def saliency_explainer(saliency_map_generator):
    """Relative Input Stability's re-explanation of a perturbed image with the SRFAMap.

    It calls generate_saliency_maps, not generate_saliency_map, which turns any error (a
    CUDA out-of-memory among them) into an all-zero map: until 2026-11-08 such a failure
    became a silent RIS value (243 of 372 rows of Kermany 256 split 1) instead of a failed job."""
    def generate_saliency_map_for_pertrubation(model, inputs, targets):
        if inputs.ndim == 4 and inputs.shape[1] == 1:
            inputs = inputs[:, 0]
        saliency_map = saliency_map_generator.generate_saliency_maps(
            np.asarray([inputs[0].astype('uint8')]), np.asarray([int(targets[0])]), n_steps=None, batch_size=1)[0]
        return saliency_map.reshape((1, 1) + saliency_map.shape)
    return generate_saliency_map_for_pertrubation


def run(test_images, test_labels, test_ids, test_saliency_maps, rfam_test_maps: dict,
        predicted_labels_test, test_features, medians,
        saliency_map_generator: SaliencyMapGenerator, extraction_parameters, model_path,
        selections=(1, 2, 3)):
    if tuple(selections) != (1, 2, 3):
        return _run_controls(test_images, test_labels, test_ids, rfam_test_maps,
                             predicted_labels_test, medians, saliency_map_generator,
                             extraction_parameters, model_path, selections)
    for rank in (1, 2, 3):
        if rank not in rfam_test_maps:
            raise ValueError(
                f'steps.metrics.run needs RFAM test maps for ranks 1-3, but rank {rank} '
                f'is missing. The caller must request ranks_test={{1,2,3}} from '
                f'steps.rfam.run before calling this step.')

    # Outputs that depend on how the RFAMs were built carry the variant, so metrics of
    # different variants on one model sit side by side; legacy PyRadiomics RFAMs ('')
    # keep the original names.
    label = rfam_engine.rfam_variant()
    variant = f'_{label}' if label else ''

    print('Saving saliency map visualizations...')
    if test_saliency_maps is not None:
        os.makedirs(f'{model_path}/maps/saliency', exist_ok=True)
    os.makedirs(f'{model_path}/maps/activation{variant}_1', exist_ok=True)
    os.makedirs(f'{model_path}/maps/activation{variant}_2', exist_ok=True)
    os.makedirs(f'{model_path}/maps/activation{variant}_3', exist_ok=True)

    with timed('metrics visualizations'):
        for i in range(test_images.shape[0]):
            image = gray2rgba(test_images[i])
            pred_label = int(predicted_labels_test[i])
            true_label = int(np.asarray(test_labels[i]).reshape(-1)[0])

            if test_saliency_maps is not None:
                blend_image_with_mask(
                    f'{model_path}/maps/saliency/{i}_label_{pred_label}_true_{true_label}.png',
                    image, test_saliency_maps[i])
            blend_image_with_mask(
                f'{model_path}/maps/activation{variant}_1/{i}_label_{pred_label}_true_{true_label}.png',
                image, rfam_test_maps[1][i])
            blend_image_with_mask(
                f'{model_path}/maps/activation{variant}_2/{i}_label_{pred_label}_true_{true_label}.png',
                image, rfam_test_maps[2][i])
            blend_image_with_mask(
                f'{model_path}/maps/activation{variant}_3/{i}_label_{pred_label}_true_{true_label}.png',
                image, rfam_test_maps[3][i])

    def activation_explainer(rank):
        return rfam_explainer(saliency_map_generator, extraction_parameters, medians, rank)

    # Every map explains the PREDICTED class, so the metrics must score that class too:
    # Faithfulness Estimate reads the model output for this target and Relative Input
    # Stability re-explains the perturbed image for it. Until 2026-11-01 the true labels were
    # passed, so on misclassified images a predicted-class map was scored against the true
    # class (metrics written before then are stale on those rows). One (1,) row per image, like
    # test_labels: quantus hands labels[i] to the explainers, which read targets[0].
    targets = np.asarray(predicted_labels_test).reshape(-1, 1)
    # The SRFAMap (SMM) is NOT scored here (2026-11-08): run_srfamap writes it once per split
    # to faithfulness_smm.csv. Until then every RFAM variant's file recomputed the SMM columns
    # too, the same work again per variant (about a quarter of the job) and a second, noisier
    # draw of the SMM stability.
    print('Computing faithfulness metrics...')
    with timed('metrics AMM1'):
        amm_metrics = saliency_map_generator.compute_map_metrics(
            test_images, rfam_test_maps[1], targets,
            activation_explainer(1))
    with timed('metrics AMM2'):
        amm_metrics2 = saliency_map_generator.compute_map_metrics(
            test_images, rfam_test_maps[2], targets,
            activation_explainer(2))
    with timed('metrics AMM3'):
        amm_metrics3 = saliency_map_generator.compute_map_metrics(
            test_images, rfam_test_maps[3], targets,
            activation_explainer(3))

    ids = np.asarray(test_ids if test_ids is not None else np.arange(test_images.shape[0]))
    table = {'ImageId': ids}
    for prefix, m in (('AMM1', amm_metrics), ('AMM2', amm_metrics2), ('AMM3', amm_metrics3)):
        table.update(metric_columns(prefix, m))
    pd.DataFrame(table).to_csv(f'{model_path}/faithfulness{variant}.csv', sep=';')


def metric_columns(prefix, m):
    """The CSV columns of one map's metrics. Faithfulness Estimate (Pearson and Spearman)
    replaced Faithfulness Correlation on 2026-11-08; older files keep the
    ``<prefix>_FaithfulnessCorrelation`` column."""
    return {f'{prefix}_FaithfulnessEstimate': np.asarray(m['faithfulnessEstimate']),
            f'{prefix}_FaithfulnessEstimateSpearman': np.asarray(m['faithfulnessEstimateSpearman']),
            f'{prefix}_Sparseness': np.asarray(m['sparseness']),
            f'{prefix}_RelativeInputStability': np.asarray(m['relativeInputStability'])}


def run_srfamap(test_images, test_ids, test_saliency_maps, predicted_labels_test,
                saliency_map_generator: SaliencyMapGenerator, model_path):
    """The SRFAMap's metrics alone, no RFAM: ``faithfulness_smm.csv`` with the SMM columns of
    ``run``, the same targets and explainer, no visualizations."""
    targets = np.asarray(predicted_labels_test).reshape(-1, 1)
    with timed('metrics SMM'):
        smm = saliency_map_generator.compute_map_metrics(
            test_images, test_saliency_maps, targets, saliency_explainer(saliency_map_generator))
    pd.DataFrame({
        'ImageId': np.asarray(test_ids if test_ids is not None else np.arange(test_images.shape[0])),
        **metric_columns('SMM', smm),
    }).to_csv(f'{model_path}/faithfulness_smm.csv', sep=';')


def _run_controls(test_images, test_labels, test_ids, rfam_test_maps, predicted_labels_test,
                  medians, saliency_map_generator, extraction_parameters, model_path, selections):
    """Metrics of control-feature RFAMs ('neg', 'zero'; rfam_engine.EXTRA_SELECTIONS), one
    file per control: ``faithfulness_<variant>_<control>.csv`` with AMM<control>_* columns
    (the SMM and ranks 1-3 are in faithfulness_<variant>.csv already). Relative Input
    Stability re-explains each perturbed image with the SAME control selection -- the
    feature is re-picked from the perturbed image's own feature IG, as a fresh RFAM would."""
    label = rfam_engine.rfam_variant()
    variant = f'_{label}' if label else ''
    for selection in selections:
        if selection not in rfam_engine.EXTRA_SELECTIONS:
            raise ValueError(f'control metrics take {rfam_engine.EXTRA_SELECTIONS}; got {selection!r}')
        if selection not in rfam_test_maps:
            raise ValueError(f'steps.metrics.run needs the {selection!r} RFAM test maps')
        maps = rfam_test_maps[selection]
        out_dir = f'{model_path}/maps/activation{variant}_{selection}'
        os.makedirs(out_dir, exist_ok=True)
        with timed(f'metrics visualizations {selection}'):
            for i in range(test_images.shape[0]):
                pred_label = int(predicted_labels_test[i])
                true_label = int(np.asarray(test_labels[i]).reshape(-1)[0])
                blend_image_with_mask(f'{out_dir}/{i}_label_{pred_label}_true_{true_label}.png',
                                      gray2rgba(test_images[i]), maps[i])

        explain = rfam_explainer(saliency_map_generator, extraction_parameters, medians, selection)
        with timed(f'metrics AMM{selection}'):
            m = saliency_map_generator.compute_map_metrics(
                test_images, maps, np.asarray(predicted_labels_test).reshape(-1, 1), explain)
        pd.DataFrame({
            'ImageId': np.asarray(test_ids if test_ids is not None else np.arange(test_images.shape[0])),
            **metric_columns(f'AMM{selection}', m),
        }).to_csv(f'{model_path}/faithfulness{variant}_{selection}.csv', sep=';')
