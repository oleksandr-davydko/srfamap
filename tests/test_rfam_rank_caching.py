"""rfam_engine builds every uncached RFAM rank in one pass and returns only what was asked."""
import os

import numpy as np

from radiomics_saliency.engines import rfam_engine
from radiomics_saliency.engines.rfam_engine import MAX_ACTIVATION_RANK, rank_file_path


class FakeGenerator:
    """generate_activation_map stand-in: rank r of image i is a constant map i*10 + r."""

    def __init__(self):
        self.calls = []

    def generate_activation_map(self, image, features, medians, target, top_features):
        self.calls.append(top_features)
        i = int(image[0, 0])
        return ([np.full(image.shape, i * 10 + r, dtype='float32') for r in range(1, top_features + 1)],
                [f'feature{r}' for r in range(1, top_features + 1)])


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
