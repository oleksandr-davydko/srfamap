"""Step 6: ROAR (remove-and-retrain). Thin wrapper over the shared core -- see
roar_kar_core.py for the implementation and steps/kar.py for the keep-and-retrain twin.
"""
from radiomics_saliency.steps import roar_kar_core


def run(*args, **kwargs):
    kwargs['roar_invert'] = False
    return roar_kar_core.run(*args, **kwargs)
