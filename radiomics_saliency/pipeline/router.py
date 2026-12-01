"""Dispatch a named pipeline step to its implementation.

This is the ONLY place that knows the string-name-to-function mapping, so
``--step <name>`` (statistical_radiomics_saliency_maps.py) and
``pipeline.driver.run_pipeline`` (the full-pipeline composition) both go through it
rather than each hand-rolling their own if/elif chain.
"""
from radiomics_saliency.steps import features, kar, metrics, occlusion, randomization, rfam, roar, saliency, train
from radiomics_saliency.timing import timed

STEP_REGISTRY = {
    'features': features.run,
    'train': train.run,
    'saliency': saliency.run,
    'rfam': rfam.run,
    'metrics': metrics.run,
    'metrics_srfamap': metrics.run_srfamap,
    'roar': roar.run,
    'kar': kar.run,
    'occlusion': occlusion.run,
    'randomization': randomization.run,
}


def dispatch(step_name: str, **kwargs):
    """Call the named step's run function with kwargs. Raises ValueError listing valid
    names if step_name is unknown."""
    if step_name not in STEP_REGISTRY:
        raise ValueError(
            f"Unknown pipeline step '{step_name}'; expected one of "
            f"{', '.join(sorted(STEP_REGISTRY))}.")
    with timed(f'step {step_name}'):
        return STEP_REGISTRY[step_name](**kwargs)
