import numpy as np
import radiomics_rs as r
import torch
from functools import partial
from tqdm import tqdm

from nn.pytorch.radiomics.glcm import GlcmFeatures
from nn.pytorch.radiomics.gldm import GldmFeatures
from nn.pytorch.radiomics.glrlm import GlrlmFeatures
from nn.pytorch.radiomics.glszm import GlszmFeatures
from nn.pytorch.radiomics.ngtdm import NgtdmFeatures

from radiomics_saliency import config

# Version of the texture-feature definitions. Bump it whenever a layer's output changes,
# so cached features, weights and maps produced by the old definitions are refused rather
# than silently mixed with new ones (see training.train_and_evaluate_model).
#   1: original release.
#   2: GLCM marginals corrected (Correlation, IMC1, MCC, SumSquares changed), ClusterTendency,
#      Contrast, JointAverage and MaximumProbability computed on p(i, j) instead of raw
#      counts, Idn and InverseVariance set to the PyRadiomics formulas, and the batched
#      output no longer interleaves examples. GLRLM RunPercentage and GLSZM ZonePercentage
#      take Np from the matrix instead of a constant / the matrix size, and NGTDM uses
#      p_i = n_i / Nvp and sums Busyness, Complexity and Strength over present grey levels
#      only. Every feature of all five layers now matches PyRadiomics on identical
#      matrices (tests/test_texture_layers_vs_pyradiomics.py). The radiomics_rs matrices
#      were corrected in the same version -- GLCM pairs at the image edges and pairs
#      touching background, GLSZM zone-size column off by one, GLDM centre no longer
#      counted as its own dependent, NGTDM s_i no longer overflowing u8 -- and now equal
#      PyRadiomics' own matrices (tests/test_texture_matrices_vs_pyradiomics.py).
#   3: GLCM is symmetric (P + P^T, PyRadiomics' default). The one-directional matrix was
#      disconnected in 45-100% of images, pinning MCC to exactly 1; on unmasked liver
#      (90 degrees, every frame) that left MCC numerically constant (sd ~1e-5), and
#      standardising it amplified rounding noise ~1e5 along attribution paths, breaking
#      IG completeness. All GLCM features change.
FEATURE_VERSION = 3

method_to_layer_dict = {
    'glcm': GlcmFeatures,
    'glrlm': GlrlmFeatures,
    'glszm': GlszmFeatures,
    'gldm': GldmFeatures,
    'ngtdm': NgtdmFeatures,
}


def get_mapping_method(method: str, **kwargs):
    if method == 'glcm':
        return partial(r.glcm_saliency_map, angle=kwargs['angle'], distance=kwargs['distance'],
                       omit_zeros=kwargs['omit_zeros'])
    elif method == 'glrlm':
        return partial(r.glrlm_saliency_map, omit_zeros=kwargs['omit_zeros'])
    elif method == 'glszm':
        return partial(r.glszm_saliency_map, omit_zeros=kwargs['omit_zeros'])
    elif method == 'gldm':
        return partial(r.gldm_saliency_map, alpha=kwargs['alpha'], delta=kwargs['delta'],
                       omit_zeros=kwargs['omit_zeros'])
    elif method == 'ngtdm':
        return partial(r.ngtdm_saliency_map, delta=kwargs['delta'], omit_zeros=kwargs['omit_zeros'])
    else:
        raise Exception('Method {} not implemented'.format(method))


def get_matrix_func_by_method(method: str, **kwargs):
    if method == 'glcm':
        return partial(r.glcm, angle=kwargs['angle'], distance=kwargs['distance'], omit_zeros=kwargs['omit_zeros'])
    elif method == 'glrlm':
        return partial(r.glrlm, omit_zeros=kwargs['omit_zeros'])
    elif method == 'glszm':
        return partial(r.glszm, omit_zeros=kwargs['omit_zeros'], max_size=kwargs['max_size'])
    elif method == 'gldm':
        return partial(r.gldm, alpha=kwargs['alpha'], delta=kwargs['delta'], omit_zeros=kwargs['omit_zeros'])
    elif method == 'ngtdm':
        return partial(r.ngtdm, delta=kwargs['delta'], omit_zeros=kwargs['omit_zeros'])
    else:
        raise Exception('Method {} not implemented'.format(method))


def cell_handouts(method, matrix, image, **parameters):
    """How many shares of a cell's attribution its back-projection hands out, so that
    projecting attribution / handouts leaves the map summing to the cell's attribution.
    0 for cells absent from the image, which no pixel receives anything from.

    GLCM: 2 pixels of each pair, and a pair is counted twice in the symmetric matrix's
    cells, so 2 * count. GLRLM, GLSZM: every pixel of every run or zone. GLDM: the centre
    and its dependents. NGTDM: n_i and p_i go to the centres, s_i also to their neighbours.
    Zones clipped into GLSZM's last column have no size in the matrix, so that column is
    counted from the image."""
    x = np.asarray(matrix, dtype='float64')
    sizes = np.arange(1, x.shape[1] + 1, dtype='float64')[None, :]
    prepared = prepare_radiomics_rs_image(image)
    if method == 'glcm':
        return 2 * x
    if method in ('glrlm', 'gldm'):
        return x * sizes
    if method == 'glszm':
        handouts = x * sizes
        last = np.zeros(x.shape, dtype='float32')
        last[:, -1] = 1
        members = get_mapping_method(method, **parameters)(
            image=prepared, attributions=prepare_radiomics_rs_attributions(last)) > 0
        handouts[:, -1] = np.bincount(prepared[members], minlength=x.shape[0])
        return handouts
    if method == 'ngtdm':
        delta = parameters['delta']
        roi = (prepared > 0) if parameters['omit_zeros'] else np.ones(prepared.shape, dtype=bool)
        padded = np.pad(roi.astype('int64'), delta)
        size = 2 * delta + 1
        neighbours = sum(padded[r:r + prepared.shape[0], c:c + prepared.shape[1]]
                         for r in range(size) for c in range(size)) - roi
        centres = roi & (neighbours > 0)
        credited = np.bincount(prepared[centres], weights=1 + neighbours[centres], minlength=x.shape[0])
        return np.stack([x[:, 0], x[:, 0], credited], axis=1)
    raise Exception('Method {} not implemented'.format(method))


def share_attributions(method, attributions, matrix, image, **parameters):
    """Cell attributions divided by their handouts (cell_handouts): a pixel then receives
    its share of a cell instead of the whole cell. Absent cells stay 0."""
    handouts = cell_handouts(method, matrix, image, **parameters)
    return np.divide(attributions, handouts, out=np.zeros(handouts.shape, dtype='float64'),
                     where=handouts > 0).astype('float32')


def prepare_radiomics_rs_image(image: np.ndarray) -> np.ndarray:
    image_array = np.asarray(image)
    image_array = np.squeeze(image_array)
    if image_array.ndim != 2:
        raise ValueError(f'Expected a 2D image for radiomics_rs, got shape {image_array.shape}')
    return np.ascontiguousarray(image_array.astype(np.uint8, copy=False))


def prepare_radiomics_rs_attributions(attributions: np.ndarray) -> np.ndarray:
    attribution_array = np.asarray(attributions)
    return np.ascontiguousarray(attribution_array.astype(np.float32, copy=False))


def index_to_feature_name(method: str, index: int):
    return ({
        'glcm': {
            0: 'Autocorrelation',
            1: 'ClusterProminence',
            2: 'ClusterShade',
            3: 'ClusterTendency',
            4: 'Contrast',
            5: 'JointAverage',
            6: 'Correlation',
            7: 'DifferenceAverage',  # 7
            8: 'DifferenceEntropy',
            9: 'DifferenceVariance',
            10: 'JointEnergy',
            11: 'JointEntropy',
            12: 'Imc1',  # 12
            13: 'Imc2',
            14: 'Idm',
            15: 'MCC',
            16: 'Idmn',
            17: 'Id',
            18: 'Idn',
            19: 'InverseVariance',  # 18
            20: 'MaximumProbability',
            21: 'SumAverage',
            22: 'SumEntropy',
            23: 'SumSquares'
        },
        'glrlm': {
            0: 'ShortRunEmphasis',
            1: 'LongRunEmphasis',
            2: 'GrayLevelNonUniformity',
            3: 'GrayLevelNonUniformityNormalized',
            4: 'RunLengthNonUniformity',
            5: 'RunLengthNonUniformityNormalized',
            6: 'RunPercentage',
            7: 'GrayLevelVariance',
            8: 'RunVariance',
            9: 'RunEntropy',
            10: 'LowGrayLevelRunEmphasis',
            11: 'HighGrayLevelRunEmphasis',
            12: 'ShortRunLowGrayLevelEmphasis',
            13: 'ShortRunHighGrayLevelEmphasis',
            14: 'LongRunLowGrayLevelEmphasis',
            15: 'LongRunHighGrayLevelEmphasis'
        },
        'glszm': {
            0: 'SmallAreaEmphasis',
            1: 'LargeAreaEmphasis',
            2: 'GrayLevelNonUniformity',
            3: 'GrayLevelNonUniformityNormalized',
            4: 'SizeZoneNonUniformity',
            5: 'SizeZoneNonUniformityNormalized',
            6: 'ZonePercentage',
            7: 'GrayLevelVariance',
            8: 'ZoneVariance',
            9: 'ZoneEntropy',
            10: 'LowGrayLevelZoneEmphasis',
            11: 'HighGrayLevelZoneEmphasis',
            12: 'SmallAreaLowGrayLevelEmphasis',
            13: 'SmallAreaHighGrayLevelEmphasis',
            14: 'LargeAreaLowGrayLevelEmphasis',
            15: 'LargeAreaHighGrayLevelEmphasis'
        },
        'gldm': {
            0: 'SmallDependenceEmphasis',
            1: 'LargeDependenceEmphasis',
            2: 'GrayLevelNonUniformity',
            3: 'DependenceNonUniformity',
            4: 'DependenceNonUniformityNormalized',
            5: 'GrayLevelVariance',
            6: 'DependenceVariance',
            7: 'DependenceEntropy',
            8: 'LowGrayLevelEmphasis',
            9: 'HighGrayLevelEmphasis',
            10: 'SmallDependenceLowGrayLevelEmphasis',
            11: 'SmallDependenceHighGrayLevelEmphasis',
            12: 'LargeDependenceLowGrayLevelEmphasis',
            13: 'LargeDependenceHighGrayLevelEmphasis'
        },
        'ngtdm': {
            0: 'Coarseness',
            1: 'Contrast',
            2: 'Busyness',
            3: 'Complexity',
            4: 'Strength'
        }
    }[method][index])


def get_method_features_list(method: str):
    return ({
        'glcm': {
            0: 'Autocorrelation',
            1: 'ClusterProminence',
            2: 'ClusterShade',
            3: 'ClusterTendency',
            4: 'Contrast',
            5: 'JointAverage',
            6: 'Correlation',
            7: 'DifferenceAverage',  # 7
            8: 'DifferenceEntropy',
            9: 'DifferenceVariance',
            10: 'JointEnergy',
            11: 'JointEntropy',
            12: 'Imc1',  # 12
            13: 'Imc2',
            14: 'Idm',
            15: 'MCC',
            16: 'Idmn',
            17: 'Id',
            18: 'Idn',
            19: 'InverseVariance',  # 18
            20: 'MaximumProbability',
            21: 'SumAverage',
            22: 'SumEntropy',
            23: 'SumSquares'
        },
        'glrlm': {
            0: 'ShortRunEmphasis',
            1: 'LongRunEmphasis',
            2: 'GrayLevelNonUniformity',
            3: 'GrayLevelNonUniformityNormalized',
            4: 'RunLengthNonUniformity',
            5: 'RunLengthNonUniformityNormalized',
            6: 'RunPercentage',
            7: 'GrayLevelVariance',
            8: 'RunVariance',
            9: 'RunEntropy',
            10: 'LowGrayLevelRunEmphasis',
            11: 'HighGrayLevelRunEmphasis',
            12: 'ShortRunLowGrayLevelEmphasis',
            13: 'ShortRunHighGrayLevelEmphasis',
            14: 'LongRunLowGrayLevelEmphasis',
            15: 'LongRunHighGrayLevelEmphasis'
        },
        'glszm': {
            0: 'SmallAreaEmphasis',
            1: 'LargeAreaEmphasis',
            2: 'GrayLevelNonUniformity',
            3: 'GrayLevelNonUniformityNormalized',
            4: 'SizeZoneNonUniformity',
            5: 'SizeZoneNonUniformityNormalized',
            6: 'ZonePercentage',
            7: 'GrayLevelVariance',
            8: 'ZoneVariance',
            9: 'ZoneEntropy',
            10: 'LowGrayLevelZoneEmphasis',
            11: 'HighGrayLevelZoneEmphasis',
            12: 'SmallAreaLowGrayLevelEmphasis',
            13: 'SmallAreaHighGrayLevelEmphasis',
            14: 'LargeAreaLowGrayLevelEmphasis',
            15: 'LargeAreaHighGrayLevelEmphasis'
        },
        'gldm': {
            0: 'SmallDependenceEmphasis',
            1: 'LargeDependenceEmphasis',
            2: 'GrayLevelNonUniformity',
            3: 'DependenceNonUniformity',
            4: 'DependenceNonUniformityNormalized',
            5: 'GrayLevelVariance',
            6: 'DependenceVariance',
            7: 'DependenceEntropy',
            8: 'LowGrayLevelEmphasis',
            9: 'HighGrayLevelEmphasis',
            10: 'SmallDependenceLowGrayLevelEmphasis',
            11: 'SmallDependenceHighGrayLevelEmphasis',
            12: 'LargeDependenceLowGrayLevelEmphasis',
            13: 'LargeDependenceHighGrayLevelEmphasis'
        },
        'ngtdm': {
            0: 'Coarseness',
            1: 'Contrast',
            2: 'Busyness',
            3: 'Complexity',
            4: 'Strength'
        }
    }[method])


def glszm_width():
    """Zone-size columns of the classifier's GLSZM (config.glszm_max_size, 0 = image width)."""
    return config.glszm_max_size or config.image_max_width


def get_feature_number(method):
    if method == 'glcm':
        return 256 * 256
    elif method == 'glrlm':
        return 256 * config.image_max_width
    elif method == 'glszm':
        return 256 * glszm_width()
    elif method == 'gldm':
        return 256 * 256
    elif method == 'ngtdm':
        return 256 * 3
    else:
        raise Exception('Method {} not implemented'.format(method))


def get_high_order_feature_number(method):
    if method == 'glcm':
        return 24
    elif method == 'glrlm':
        return 16
    elif method == 'glszm':
        return 16
    elif method == 'gldm':
        return 14
    elif method == 'ngtdm':
        return 5
    else:
        raise Exception('Method {} not implemented'.format(method))


def get_matrix_shape(method):
    if method == 'glcm':
        return (256, 256)
    elif method == 'glrlm':
        return (256, config.image_max_width)
    elif method == 'glszm':
        return (256, glszm_width())
    elif method == 'gldm':
        return (256, 256)
    elif method == 'ngtdm':
        return (256, 3)
    else:
        raise Exception('Method {} not implemented'.format(method))


def get_feature_vector(method, module, image, mask=None):
    mats = []
    for idx, im in enumerate(image):
        current_mask = None if mask is None else mask[idx].astype('uint8')
        if current_mask is None:
            mat = method(im.astype('uint8')).astype('float32')
        else:
            mat = method(im.astype('uint8'), mask=current_mask).astype('float32')
        mats.append(mat)
    try:
        mats = torch.from_numpy(np.asarray(mats))
        return module(mats.to(config.device))
    except ValueError:
        mats = torch.concatenate(
            [module(torch.from_numpy(mat.reshape((1,) + mat.shape)).to(config.device)).unsqueeze(0) for mat in mats])
    return mats


def get_texture_matrices(image, feature_configs, mask=None):
    matrices = []
    prepared_image = prepare_radiomics_rs_image(image)
    prepared_mask = None if mask is None else np.ascontiguousarray(np.asarray(mask).astype(np.uint8, copy=False))
    for method, parameters in feature_configs:
        first_order_features_method = get_matrix_func_by_method(method, **parameters)
        try:
            if prepared_mask is None:
                matrices.append(first_order_features_method(prepared_image).astype('float32'))
            else:
                matrices.append(first_order_features_method(prepared_image, mask=prepared_mask).astype('float32'))
        except:
            print(method)
    return matrices


def get_occluded_matrix_func_by_method(method: str, **kwargs):
    """Batched, incremental counterpart of get_matrix_func_by_method for occluded copies:
    f(image, boxes, threads) -> (K, rows, cols) float32, row k equal to the method's matrix
    of `image` with box k (inclusive r0, r1, c0, c1) masked out (radiomics_rs/src/occlusion.rs)."""
    if method == 'glcm':
        return partial(r.occluded_glcm, angle=kwargs['angle'], distance=kwargs['distance'],
                       omit_zeros=kwargs['omit_zeros'])
    elif method == 'glrlm':
        return partial(r.occluded_glrlm, omit_zeros=kwargs['omit_zeros'])
    elif method == 'glszm':
        return partial(r.occluded_glszm, omit_zeros=kwargs['omit_zeros'], max_size=kwargs['max_size'])
    elif method == 'gldm':
        return partial(r.occluded_gldm, alpha=kwargs['alpha'], delta=kwargs['delta'], omit_zeros=kwargs['omit_zeros'])
    elif method == 'ngtdm':
        return partial(r.occluded_ngtdm, delta=kwargs['delta'], omit_zeros=kwargs['omit_zeros'])
    else:
        raise Exception('Method {} not implemented'.format(method))


def get_occluded_texture_matrices(image, feature_configs, boxes, threads=0):
    """get_texture_matrices of every occluded copy of `image` at once: one (K, rows, cols)
    float32 array per configuration, row k equal to
    get_texture_matrices(image, feature_configs, mask=<box k set to 1>)[i].

    `boxes` is (K, 4) of inclusive (r0, r1, c0, c1). Only the cells a box can change are
    recomputed (see radiomics_rs/src/occlusion.rs), so a copy costs about the patch's
    neighbourhood instead of the whole image. `threads` 0 uses rayon's global pool
    (RAYON_NUM_THREADS)."""
    prepared_image = prepare_radiomics_rs_image(image)
    boxes = np.ascontiguousarray(np.asarray(boxes, dtype=np.int64).reshape(-1, 4))
    return [get_occluded_matrix_func_by_method(method, **parameters)(prepared_image, boxes, threads=int(threads))
            for method, parameters in feature_configs]


def generate_features(images, feature_configs, use_progress=False, masks=None):
    feature_blocks = []
    with torch.no_grad():
        for method, parameters in feature_configs:
            first_order_features_method = get_matrix_func_by_method(method, **parameters)
            high_order_features_module = method_to_layer_dict[method]().to(config.device)
            features = []
            image_iterator = enumerate(tqdm(images) if use_progress else images)
            for idx, image in image_iterator:
                image = image.reshape((1,) + image.shape)
                current_mask = None if masks is None else masks[idx].reshape((1,) + masks[idx].shape)
                if image.max() == 0:
                    features.append(torch.zeros((image.shape[0], get_high_order_feature_number(method))).to(config.device))
                else:
                    fv = get_feature_vector(first_order_features_method, high_order_features_module, image, mask=current_mask).to(config.device)
                    features.append(fv)
            features = torch.concatenate(features, dim=0)
            feature_blocks.append(features)
        features_together = torch.cat(feature_blocks, dim=1)
    # Texture properties that normalize by a matrix sum (entropy, correlation, ...)
    # evaluate 0/0 when a mask empties the matrix, which ROAR does at high removal
    # shares. The resulting NaN propagates through mean/std into the entire cached
    # feature tensor and silently poisons training. An undefined property carries no
    # information, so record it as zero. Only values that are already non-finite are
    # touched, so runs that currently produce clean features are unaffected.
    features_together = torch.nan_to_num(features_together, nan=0.0, posinf=0.0, neginf=0.0)
    return features_together
