"""Step 5: XAI faithfulness metrics + visualization.

Visualizes the test-set saliency map and the top-3 RFAM ranks as PNG overlays, then
computes faithfulness/stability/sparseness metrics (via
``SaliencyMapGenerator.compute_map_metrics``) for the saliency map (SMM) and each RFAM
rank (AMM1/2/3), writing ``faithfulness.csv`` (``faithfulness_<variant>.csv`` for any RFAM
variant but the legacy PyRadiomics one; see ``rfam_engine.rfam_variant``).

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
    """Relative Input Stability's re-explanation of a perturbed image with the SRFAMap."""
    def generate_saliency_map_for_pertrubation(model, inputs, targets):
        if inputs.ndim == 4 and inputs.shape[1] == 1:
            inputs = inputs[:, 0]
        saliency_map = saliency_map_generator.generate_saliency_map(inputs[0].astype('uint8'), int(targets[0]))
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
    os.makedirs(f'{model_path}/maps/saliency', exist_ok=True)
    os.makedirs(f'{model_path}/maps/activation{variant}_1', exist_ok=True)
    os.makedirs(f'{model_path}/maps/activation{variant}_2', exist_ok=True)
    os.makedirs(f'{model_path}/maps/activation{variant}_3', exist_ok=True)

    with timed('metrics visualizations'):
        for i in range(test_images.shape[0]):
            image = gray2rgba(test_images[i])
            pred_label = int(predicted_labels_test[i])
            true_label = int(np.asarray(test_labels[i]).reshape(-1)[0])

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

    generate_saliency_map_for_pertrubation = saliency_explainer(saliency_map_generator)

    # Every map explains the PREDICTED class, so the metrics must score that class too:
    # Faithfulness Correlation reads the model output for this target and Relative Input
    # Stability re-explains the perturbed image for it. Until 2026-11-01 the true labels were
    # passed, so on misclassified images a predicted-class map was scored against the true
    # class (scripts/fcris_pred_unit.py recomputes those rows). One (1,) row per image, like
    # test_labels: quantus hands labels[i] to the explainers, which read targets[0].
    targets = np.asarray(predicted_labels_test).reshape(-1, 1)
    print('Computing faithfulness metrics...')
    with timed('metrics SMM'):
        smm_metrics = saliency_map_generator.compute_map_metrics(
            test_images, test_saliency_maps, targets,
            generate_saliency_map_for_pertrubation)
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

    columns = [
        'ImageId',
        'SMM_FaithfulnessCorrelation',
        'SMM_Sparseness',
        'SMM_RelativeInputStability',
        'AMM1_FaithfulnessCorrelation',
        'AMM1_Sparseness',
        'AMM1_RelativeInputStability',
        'AMM2_FaithfulnessCorrelation',
        'AMM2_Sparseness',
        'AMM2_RelativeInputStability',
        'AMM3_FaithfulnessCorrelation',
        'AMM3_Sparseness',
        'AMM3_RelativeInputStability',
    ]

    faithfulness_metrics_data = np.column_stack([
            np.asarray(test_ids if test_ids is not None else np.arange(test_images.shape[0])),
        np.asarray(smm_metrics['faithfulnessCorrelation']),
        np.asarray(smm_metrics['sparseness']),
        np.asarray(smm_metrics['relativeInputStability']),
        np.asarray(amm_metrics['faithfulnessCorrelation']),
        np.asarray(amm_metrics['sparseness']),
        np.asarray(amm_metrics['relativeInputStability']),
        np.asarray(amm_metrics2['faithfulnessCorrelation']),
        np.asarray(amm_metrics2['sparseness']),
        np.asarray(amm_metrics2['relativeInputStability']),
        np.asarray(amm_metrics3['faithfulnessCorrelation']),
        np.asarray(amm_metrics3['sparseness']),
        np.asarray(amm_metrics3['relativeInputStability']),
    ])

    faithfulness_metrics_df = pd.DataFrame(columns=columns, data=faithfulness_metrics_data)
    faithfulness_metrics_df.to_csv(f'{model_path}/faithfulness{variant}.csv', sep=';')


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
        prefix = f'AMM{selection}'
        columns = ['ImageId', f'{prefix}_FaithfulnessCorrelation', f'{prefix}_Sparseness',
                   f'{prefix}_RelativeInputStability']
        data = np.column_stack([
            np.asarray(test_ids if test_ids is not None else np.arange(test_images.shape[0])),
            np.asarray(m['faithfulnessCorrelation']), np.asarray(m['sparseness']),
            np.asarray(m['relativeInputStability'])])
        pd.DataFrame(columns=columns, data=data).to_csv(
            f'{model_path}/faithfulness{variant}_{selection}.csv', sep=';')
