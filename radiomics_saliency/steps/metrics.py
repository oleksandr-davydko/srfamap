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


def run(test_images, test_labels, test_ids, test_saliency_maps, rfam_test_maps: dict,
        predicted_labels_test, test_features, medians,
        saliency_map_generator: SaliencyMapGenerator, extraction_parameters, model_path):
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

    def generate_activation_map_for_pertrubation(model, inputs, targets):
        # quantus hands back whatever shape compute_map_metrics passed in -- (N, 1, H, W) --
        # so drop the channel axis to get plain (N, H, W) images again.
        if inputs.ndim == 4 and inputs.shape[1] == 1:
            inputs = inputs[:, 0]
        features = generate_features(inputs, extraction_parameters, False)
        activation_map, _ = saliency_map_generator.generate_activation_map(
            inputs[0], features[0], medians, int(targets[0]))
        activation_map = np.asarray(activation_map)[0]
        # Match the (N, 1, H, W) convention compute_map_metrics passes as a_batch/x_batch,
        # so quantus's own reshape/compare logic sees consistent shapes throughout.
        activation_map = activation_map.reshape((1, 1) + activation_map.shape).astype('float64')
        return activation_map

    def generate_saliency_map_for_pertrubation(model, inputs, targets):
        if inputs.ndim == 4 and inputs.shape[1] == 1:
            inputs = inputs[:, 0]
        saliency_map = saliency_map_generator.generate_saliency_map(inputs[0].astype('uint8'), int(targets[0]))
        return saliency_map.reshape((1, 1) + saliency_map.shape)

    print('Computing faithfulness metrics...')
    with timed('metrics SMM'):
        smm_metrics = saliency_map_generator.compute_map_metrics(
            test_images, test_saliency_maps, test_labels,
            generate_saliency_map_for_pertrubation)
    with timed('metrics AMM1'):
        amm_metrics = saliency_map_generator.compute_map_metrics(
            test_images, rfam_test_maps[1], test_labels,
            generate_activation_map_for_pertrubation)
    with timed('metrics AMM2'):
        amm_metrics2 = saliency_map_generator.compute_map_metrics(
            test_images, rfam_test_maps[2], test_labels,
            generate_activation_map_for_pertrubation)
    with timed('metrics AMM3'):
        amm_metrics3 = saliency_map_generator.compute_map_metrics(
            test_images, rfam_test_maps[3], test_labels,
            generate_activation_map_for_pertrubation)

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
