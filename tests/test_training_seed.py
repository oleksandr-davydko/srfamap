"""Every training run gets its own reproducible torch seed: base models are keyed by
'<dataset>/<split>', ROAR/KAR retrains by '<dataset>/<split>/<condition dir>', and a
deliberate re-run by its attempt number."""
import itertools
import os

import torch

from radiomics_saliency.models import get_model
from radiomics_saliency.steps.roar_kar_core import output_dir
from radiomics_saliency.training import base_seed_key, training_seed

SHARES = [10, 30, 50, 70, 90]


def _all_keys(dataset='liver', splits=range(20)):
    keys = []
    for split in splits:
        base = f'/out/{dataset}/{split}'
        keys.append(base_seed_key(base))
        for invert, (roar_map, rank, signs) in itertools.product(
                (True, False),
                [('saliency', None, ('postop', 'random-control', 'least-attributed', 'both'))]
                + [('activation', r, ('postop', 'random-control', 'least-attributed'))
                   for r in (1, 2, 3)]):
            for sign, share in itertools.product(signs, SHARES):
                d = output_dir(base, sign, share, invert, roar_map, rank)
                keys.append(f'{base_seed_key(base)}/{d.rsplit("/", 1)[1]}')
    return keys


def test_base_key_ignores_where_the_tree_lives():
    assert base_seed_key('/home/a/results_liver_v2/liver/3') == 'liver/3'
    assert base_seed_key('/home/b/elsewhere/liver/3/') == 'liver/3'
    if os.sep == '\\':                      # native separators only
        assert base_seed_key('C:\\r\\liver\\3\\') == 'liver/3'


def test_seed_is_reproducible_and_in_torch_range():
    s = training_seed('liver/3/keep_postop_p10', 0)
    assert s == training_seed('liver/3/keep_postop_p10', 0)
    assert 0 <= s < 2 ** 31


def test_every_training_of_a_study_has_a_unique_seed():
    keys = _all_keys('liver') + _all_keys('liver_masked') + _all_keys('kermany_pneumonia')
    assert len(set(keys)) == len(keys) == 3 * 20 * 131      # base + 130 conditions
    seeds = [training_seed(k, a) for k in keys for a in range(3)]
    assert len(set(seeds)) == len(seeds)


def test_attempt_changes_the_seed():
    assert training_seed('liver/3', 0) != training_seed('liver/3', 1)


def test_seed_fixes_initial_weights():
    def build(seed):
        torch.manual_seed(seed)
        return get_model('mlp', 'cpu', 223, 2)
    a, b, c = build(training_seed('liver/3', 0)), build(training_seed('liver/3', 0)), \
        build(training_seed('liver/3', 1))
    for x, y in zip(a.state_dict().values(), b.state_dict().values()):
        assert torch.equal(x, y)
    assert not torch.equal(a.state_dict()['classification_model.0.weight'],
                           c.state_dict()['classification_model.0.weight'])
