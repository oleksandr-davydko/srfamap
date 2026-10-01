"""Evaluate PyRadiomics' own feature code on a given texture matrix.

PyRadiomics normally builds its matrices from an image. Comparing image-to-image would
mix differences in matrix construction with differences in the feature formulas, so
instead each RadiomicsX class is handed exactly the matrix our layer receives. The
adapter repeats what that class does after counting (keep the grey levels present,
derive the totals its matrix step derives), then calls its _calculateCoefficients and
get<Feature>FeatureValue methods unchanged.

Grey levels use the layers' indexing: matrix row r is grey level r + 1.
"""
import logging

import numpy as np
import SimpleITK as sitk
from radiomics.gldm import RadiomicsGLDM
from radiomics.glcm import RadiomicsGLCM
from radiomics.glrlm import RadiomicsGLRLM
from radiomics.glszm import RadiomicsGLSZM
from radiomics.ngtdm import RadiomicsNGTDM

logging.getLogger('radiomics').setLevel(logging.ERROR)

_IMAGE = sitk.GetImageFromArray(np.arange(16, dtype=np.float64).reshape(4, 4))
_MASK = sitk.GetImageFromArray(np.ones((4, 4), dtype=np.uint8))
_SETTINGS = {'binWidth': 1, 'force2D': True}
_INSTANCES = {}


def _instance(cls, **extra):
    key = (cls, tuple(sorted(extra.items())))
    if key not in _INSTANCES:
        _INSTANCES[key] = cls(_IMAGE, _MASK, **_SETTINGS, **extra)
    return _INSTANCES[key]


def _present_rows(matrix):
    return np.where(matrix.sum(axis=1) > 0)[0]


def glcm(matrix, names, ng=256):
    obj = _instance(RadiomicsGLCM, symmetricalGLCM=False)
    present = np.where((matrix.sum(0) + matrix.sum(1)) > 0)[0]
    sub = matrix[np.ix_(present, present)]
    obj.P_glcm = (sub / sub.sum())[None, :, :, None]
    obj.coefficients = {'grayLevels': present + 1, 'Ng': ng}
    obj._calculateCoefficients()
    return _features(obj, names)


def glrlm(matrix, names):
    obj = _instance(RadiomicsGLRLM)
    present = _present_rows(matrix)
    obj.P_glrlm = matrix[present][None, :, :, None]
    nr = obj.P_glrlm.sum((1, 2))
    obj.coefficients = {'grayLevels': present + 1, 'Ng': 256, 'Nr': nr}
    obj._calculateCoefficients()
    return _features(obj, names)


def glszm(matrix, names):
    obj = _instance(RadiomicsGLSZM)
    present = _present_rows(matrix)
    obj.P_glszm = matrix[present][None, :, :]
    obj.coefficients = {'grayLevels': present + 1, 'Ng': 256}
    obj._calculateCoefficients()
    return _features(obj, names)


def gldm(matrix, names):
    # RadiomicsGLDM derives its totals at the end of _calculateMatrix rather than in
    # _calculateCoefficients; these lines mirror that tail exactly.
    obj = _instance(RadiomicsGLDM)
    present = _present_rows(matrix)
    p = matrix[present][None, :, :]
    jvector = np.arange(1, p.shape[2] + 1, dtype='float64')
    pd, pg = p.sum(1), p.sum(2)
    empty = np.where(pd.sum(0) == 0)
    p, jvector, pd = np.delete(p, empty, 2), np.delete(jvector, empty), np.delete(pd, empty, 1)
    nz = pd.sum(1)
    nz[nz == 0] = 1
    obj.P_gldm = p
    obj.coefficients = {'grayLevels': present + 1, 'Ng': 256, 'Nz': nz, 'pd': pd, 'pg': pg,
                        'ivector': (present + 1).astype(float), 'jvector': jvector}
    # RadiomicsGLDM has no _calculateCoefficients: the coefficients above are all it uses.
    return _features(obj, names)


def ngtdm(matrix, names):
    """Our NGTDM rows are [n_i, p_i, s_i]; PyRadiomics' are [n_i, s_i, grey level]."""
    obj = _instance(RadiomicsNGTDM)
    present = np.where(matrix[:, 0] > 0)[0]
    obj.P_ngtdm = np.stack([matrix[present, 0], matrix[present, 2], present + 1.0], axis=1)[None]
    obj.coefficients = {'grayLevels': present + 1, 'Ng': 256}
    obj._calculateCoefficients()
    return _features(obj, names)


def _features(obj, names):
    return np.array([float(np.nanmean(np.ravel(getattr(obj, f'get{n}FeatureValue')())))
                     for n in names])


REFERENCE = {'glcm': glcm, 'glrlm': glrlm, 'glszm': glszm, 'gldm': gldm, 'ngtdm': ngtdm}
