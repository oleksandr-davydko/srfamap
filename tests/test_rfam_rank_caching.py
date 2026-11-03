"""rfam_engine builds every uncached RFAM rank in one pass and returns only what was asked."""
import os

import numpy as np
import pytest
import torch

from radiomics_saliency.engines import rfam_engine
from radiomics_saliency.engines.rfam_engine import MAX_ACTIVATION_RANK, rank_file_path
from radiomics_saliency.engines.saliency_engine import select_feature_indices


CONTROL_VALUE = {'neg': 7, 'zero': 8}


class FakeGenerator:
    """generate_activation_map stand-in: rank r of image i is a constant map i*10 + r; the
    control features 'neg'/'zero' are i*10 + 7 / 8."""

    def __init__(self):
        self.calls = []

    def generate_activation_map(self, image, features, medians, target, top_features=1, selections=None):
        if selections is None:
            self.calls.append(top_features)
            selections = range(1, top_features + 1)
        else:
            self.calls.append(tuple(selections))
        i = int(image[0, 0])
        return ([np.full(image.shape, i * 10 + CONTROL_VALUE.get(s, s), dtype='float32') for s in selections],
                [f'feature{s}' for s in selections])


def _images(n=4):
    return np.stack([np.full((5, 5), i, dtype='uint8') for i in range(n)])


def _run(tmp_path, gen, ranks, **kwargs):
    images = _images()
    return rfam_engine.generate_and_cache_activation_ranks(
        images, np.zeros((len(images), 3)), np.zeros(len(images)), None, gen, str(tmp_path),
        'train', ranks, **kwargs)


def test_first_rank_request_builds_and_caches_all_ranks_in_one_pass(tmp_path):
    gen = FakeGenerator()
    result = _run(tmp_path, gen, {1})
    assert set(result) == {1}                                   # only what was asked
    assert gen.calls == [MAX_ACTIVATION_RANK] * 4               # one top-rank pass per image
    for r in range(1, MAX_ACTIVATION_RANK + 1):
        cached = np.load(rank_file_path(str(tmp_path), 'train', r))
        assert cached[:, 0, 0].tolist() == [i * 10 + r for i in range(4)]


def test_later_ranks_come_from_the_cache(tmp_path):
    gen = FakeGenerator()
    _run(tmp_path, gen, {1})
    gen.calls.clear()
    result = _run(tmp_path, gen, {2})
    assert gen.calls == []
    assert result[2][:, 0, 0].tolist() == [i * 10 + 2 for i in range(4)]


def test_without_filling_only_requested_ranks_are_cached(tmp_path):
    gen = FakeGenerator()
    _run(tmp_path, gen, {1}, fill_missing_ranks=False)
    assert gen.calls == [1] * 4
    assert os.path.exists(rank_file_path(str(tmp_path), 'train', 1))
    assert not os.path.exists(rank_file_path(str(tmp_path), 'train', 2))


def test_filling_skips_ranks_already_cached(tmp_path):
    gen = FakeGenerator()
    _run(tmp_path, gen, {3}, fill_missing_ranks=False)     # rank 3 cached on its own
    gen.calls.clear()
    _run(tmp_path, gen, {1})
    assert gen.calls == [2] * 4                                 # ranks 1-2 only, one pass
    assert os.path.exists(rank_file_path(str(tmp_path), 'train', 2))


def test_a_control_feature_builds_both_controls_and_no_ranks(tmp_path):
    gen = FakeGenerator()
    result = _run(tmp_path, gen, {'neg'})
    assert set(result) == {'neg'}
    assert gen.calls == [('neg', 'zero')] * 4                   # one pass, controls only
    for s in ('neg', 'zero'):
        cached = np.load(rank_file_path(str(tmp_path), 'train', s))
        assert cached[:, 0, 0].tolist() == [i * 10 + CONTROL_VALUE[s] for i in range(4)]
    assert not os.path.exists(rank_file_path(str(tmp_path), 'train', 1))
    # the control table is separate; the ranks' Top-N table is not written
    assert os.path.exists(f'{tmp_path}/maps/train_activation_control_features.csv')
    assert not os.path.exists(f'{tmp_path}/maps/train_activation_top_features.csv')


def test_controls_with_ranks_cached_leave_the_rank_caches_alone(tmp_path):
    gen = FakeGenerator()
    _run(tmp_path, gen, {1})
    before = {r: os.path.getmtime(rank_file_path(str(tmp_path), 'train', r)) for r in (1, 2, 3)}
    gen.calls.clear()
    result = _run(tmp_path, gen, {1, 2, 3, 'zero'})
    assert gen.calls == [('neg', 'zero')] * 4
    assert result[2][:, 0, 0].tolist() == [i * 10 + 2 for i in range(4)]
    assert result['zero'][:, 0, 0].tolist() == [i * 10 + 8 for i in range(4)]
    assert before == {r: os.path.getmtime(rank_file_path(str(tmp_path), 'train', r)) for r in (1, 2, 3)}


def test_ranks_and_controls_missing_together_share_one_pass(tmp_path):
    gen = FakeGenerator()
    result = _run(tmp_path, gen, {2, 'neg'})
    assert gen.calls == [(1, 2, 3, 'neg', 'zero')] * 4
    assert result[2][:, 0, 0].tolist() == [i * 10 + 2 for i in range(4)]
    assert result['neg'][:, 0, 0].tolist() == [i * 10 + 7 for i in range(4)]
    with open(f'{tmp_path}/maps/train_activation_top_features.csv') as f:
        assert f.readline().strip() == 'ImageId;Top1;Top2;Top3'
        assert f.readline().strip() == '0;feature1;feature2;feature3'
    with open(f'{tmp_path}/maps/train_activation_control_features.csv') as f:
        assert f.readline().strip() == 'ImageId;Neg;Zero'
        assert f.readline().strip() == '0;featureneg;featurezero'


def test_selection_keys_and_names(tmp_path):
    assert rfam_engine.parse_activation_rank('2') == 2
    assert rfam_engine.parse_activation_rank('neg') == 'neg'
    for bad in (0, 4, 'pos', None):
        with pytest.raises(ValueError):
            rfam_engine.parse_activation_rank(bad)
    assert os.path.basename(rank_file_path('m', 'test', 1)).startswith('test_activation_rank1')
    assert os.path.basename(rank_file_path('m', 'test', 'zero')).startswith('test_activation_zero')
    from radiomics_saliency.steps.roar_kar_core import output_dir
    assert os.path.basename(output_dir('m', 'postop', 10, True, 'activation', 'neg')).startswith('keep_rfamneg_')


def test_select_feature_indices():
    attr = torch.tensor([[0.5, -0.9, 0.001, 2.0, -0.002, 1.0]])
    assert select_feature_indices(attr, [1, 2, 3]) == [3, 5, 0]
    assert select_feature_indices(attr, ['neg', 'zero']) == [1, 2]
    # the ranks match the argsort ranks 1-3 were always built with
    legacy = torch.argsort(attr, descending=True).numpy()[0][:3].tolist()
    assert select_feature_indices(attr, [1, 2, 3]) == legacy
