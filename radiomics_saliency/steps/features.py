"""Step 1: radiomic feature-extraction configuration.

Feature *extraction* itself (the Rust texture-matrix pipeline + PyTorch high-order-feature
layers) lives in ``radiomics_saliency/feature_extraction.py`` and is invoked by
``steps/train.py`` (base model) and ``steps/roar_kar_core.py`` (retrain). This step owns
only the fixed configuration list every other step is handed, moved verbatim out of
``experiment.py``.
"""
from radiomics_saliency import config


def build_extraction_parameters(image_max_width: int):
    """The 14 GLCM/GLRLM/GLSZM/GLDM/NGTDM configurations used throughout the pipeline.

    ``image_max_width`` only affects the GLSZM ``max_size`` entry, and only while
    ``config.glszm_max_size`` is 0 (--glszm-max-size sets it). Alpha/delta/distance
    values are fixed here rather than CLI-configurable; the CLI's ``-a/-dl/-z`` flags are
    accepted for backward compatibility but unused (see statistical_radiomics_saliency_maps.py).
    """
    return [
        ('glcm', {'angle': 0, 'distance': 1, 'omit_zeros': True}),
        ('glcm', {'angle': 0, 'distance': 2, 'omit_zeros': True}),
        ('glcm', {'angle': 0, 'distance': 3, 'omit_zeros': True}),
        ('glcm', {'angle': 90, 'distance': 1, 'omit_zeros': True}),
        ('glcm', {'angle': 135, 'distance': 1, 'omit_zeros': True}),
        ('glrlm', {'omit_zeros': True}),
        ('glszm', {'omit_zeros': True, 'max_size': config.glszm_max_size or image_max_width}),
        ('gldm', {'alpha': 1, 'delta': 3, 'omit_zeros': True}),
        ('gldm', {'alpha': 1, 'delta': 5, 'omit_zeros': True}),
        ('gldm', {'alpha': 2, 'delta': 3, 'omit_zeros': True}),
        ('gldm', {'alpha': 2, 'delta': 5, 'omit_zeros': True}),
        ('ngtdm', {'delta': 1, 'omit_zeros': True}),
        ('ngtdm', {'delta': 2, 'omit_zeros': True}),
        ('ngtdm', {'delta': 3, 'omit_zeros': True}),
    ]


def run(image_max_width: int):
    """Router-facing alias of build_extraction_parameters, for `--step features`."""
    return build_extraction_parameters(image_max_width)
