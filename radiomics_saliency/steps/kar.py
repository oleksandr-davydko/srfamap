"""Step 7: KAR (keep-and-retrain). Thin wrapper over the shared core -- see
roar_kar_core.py for the implementation and steps/roar.py for the remove-and-retrain twin.
"""
from radiomics_saliency.steps import roar_kar_core


def run(*args, **kwargs):
    kwargs['roar_invert'] = True
    return roar_kar_core.run(*args, **kwargs)
