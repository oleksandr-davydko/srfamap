"""Locations shared by the experiment scripts.

Run every script from the repository root as a module, for example

    python -m experiments.exp4_model_randomisation.model_randomization_compare --help

Result trees and datasets live outside the repository. Two environment variables point to them:

    SRFAMAP_RESULTS   root of the result trees  (default: <repository>/results)
    SRFAMAP_DATA      root of the datasets      (default: <repository>/datasets)
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLI = os.path.join(REPO, 'statistical_radiomics_saliency_maps.py')
RESULTS = os.path.abspath(os.path.expanduser(os.environ.get('SRFAMAP_RESULTS', os.path.join(REPO, 'results'))))
DATA = os.path.abspath(os.path.expanduser(os.environ.get('SRFAMAP_DATA', os.path.join(REPO, 'datasets'))))
PYTHON = sys.executable

if REPO not in sys.path:
    sys.path.insert(0, REPO)
