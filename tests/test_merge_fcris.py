"""scripts/merge_fcris.py replaces only the recomputed (misclassified) rows of the
faithfulness and stability columns, keeps the original once, and is idempotent."""
import importlib.util
import os
import sys

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location(
    'merge_fcris', os.path.join(os.path.dirname(__file__), '..', 'scripts', 'merge_fcris.py'))
merge_fcris = importlib.util.module_from_spec(spec)
spec.loader.exec_module(merge_fcris)

COLS = ['SMM_FaithfulnessCorrelation', 'SMM_Sparseness', 'SMM_RelativeInputStability']


def _tree(tmp_path, fix_ids=(11, 13)):
    split = tmp_path / '0'
    split.mkdir()
    metrics = pd.DataFrame({'ImageId': [10, 11, 12, 13]} | {c: [0.0] * 4 for c in COLS})
    metrics.to_csv(split / 'faithfulness_v.csv', sep=';')
    fix = pd.DataFrame({'Index': [1, 3], 'ImageId': list(fix_ids), 'Predicted': [1, 0], 'True': [0, 1],
                        'SMM_FaithfulnessCorrelation': [0.5, 0.7], 'SMM_RelativeInputStability': [2.0, 3.0]})
    fix.to_csv(split / 'fcris_pred_v.csv', sep=';')
    return split


def test_only_the_misclassified_rows_change(tmp_path, monkeypatch):
    split = _tree(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['merge_fcris.py', str(tmp_path)])
    for _ in range(2):                                     # the second run reads the backup again
        merge_fcris.main()
        merged = pd.read_csv(split / 'faithfulness_v.csv', sep=';', index_col=0)
        assert np.allclose(merged['SMM_FaithfulnessCorrelation'], [0, 0.5, 0, 0.7])
        assert np.allclose(merged['SMM_RelativeInputStability'], [0, 2.0, 0, 3.0])
        assert np.allclose(merged['SMM_Sparseness'], 0)
    original = pd.read_csv(split / 'faithfulness_v.pre_pred_fix.csv', sep=';', index_col=0)
    assert np.allclose(original[COLS], 0)


def test_mismatched_rows_leave_the_file_alone(tmp_path):
    split = _tree(tmp_path, fix_ids=(11, 99))
    assert 'DO NOT MATCH' in merge_fcris.merge(str(split), 'v')
    assert (split / 'faithfulness_v.csv').exists()
    assert not (split / 'faithfulness_v.pre_pred_fix.csv').exists()
    assert np.allclose(pd.read_csv(split / 'faithfulness_v.csv', sep=';', index_col=0)[COLS], 0)
