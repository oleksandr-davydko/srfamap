"""--step predict writes the base model's per-image test predictions, keyed by the image's
index in the full dataset, so subgroups of the test set (the TB hospitals) can be scored."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from radiomics_saliency.pipeline import driver


def test_predict_writes_one_row_per_test_image(tmp_path, monkeypatch):
    predictions = {'train': [0, 1, 1], 'dev': [1], 'test': [1, 0, 0, 1]}
    trainer = SimpleNamespace(
        train_indices=np.arange(3), val_indices=np.arange(3, 4),
        eval_model_by_indices=lambda idx: (predictions['train'] if len(idx) == 3 else predictions['dev'], {}, ''),
        eval_test_model=lambda: (predictions['test'], {}, ''))
    calls = []

    def fake_dispatch(step, **kwargs):
        calls.append(step)
        assert step == 'train' and kwargs['skip_training'] is True
        return None, trainer, torch.zeros(4, 2), torch.zeros(4, 2), None, None

    monkeypatch.setattr(driver.router, 'dispatch', fake_dispatch)
    images = np.zeros((4, 8, 8), dtype='uint8')
    test_images = np.zeros((4, 8, 8), dtype='uint8')
    rows = driver.run_single_step('predict', images, np.array([0, 1, 1, 0]), np.arange(3), np.arange(3, 4),
                                  test_images, np.array([[1], [0], [1], [1]]), 'cpu', str(tmp_path),
                                  test_ids=np.array([17, 3, 250, 99]), model_type_name='mlp')
    written = pd.read_csv(tmp_path / 'test_predictions.csv')
    assert calls == ['train']
    assert written.ImageId.tolist() == [17, 3, 250, 99]
    assert written.label.tolist() == [1, 0, 1, 1]
    assert written.predicted.tolist() == [1, 0, 0, 1]
    assert rows.equals(written)
