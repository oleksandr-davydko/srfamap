"""Backward-compatible shim.

``run_experiment``'s implementation moved to ``pipeline.driver.run_pipeline`` as part of
splitting this file into one module per pipeline step:

  steps/features.py       - step 1: feature-extraction configuration
  steps/train.py          - step 2: model training
  steps/saliency.py       - step 3: SRFAMap (Integrated-Gradients) map generation
  steps/rfam.py           - step 4: RFAM (activation) map generation
  steps/metrics.py        - step 5: XAI faithfulness metrics + visualization
  steps/roar.py           - step 6: ROAR (remove-and-retrain)
  steps/kar.py            - step 7: KAR (keep-and-retrain)
  pipeline/router.py      - dispatch a single named step
  pipeline/driver.py      - compose steps into the full pipeline, or run just one

This module re-exports ``run_pipeline`` under its old name so
``statistical_radiomics_saliency_maps.py``'s ``from radiomics_saliency.experiment import
run_experiment`` keeps working unchanged.
"""
from radiomics_saliency.pipeline.driver import run_pipeline as run_experiment

__all__ = ['run_experiment']
