"""scripts/ig_reference_study.py statistics and scripts/run_ig_reference_study.py commands
(review weakness 4, 2026-10-27)."""
import importlib.util
import os

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(__file__), '..')


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, 'scripts', f'{name}.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


study = load('ig_reference_study')
runner = load('run_ig_reference_study')


def test_identical_maps_agree_fully_and_shuffled_ones_near_chance():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(200, 200))     # large enough that the chance overlap is not noise
    assert study.top_overlap(a, a) == (1.0, pytest.approx((a > 0).sum() * 0.1 / a.size, rel=0.05))
    rho, sign = study.rank_agreement(a, a)
    assert rho == pytest.approx(1.0) and sign == 1.0
    b = rng.permutation(a.reshape(-1)).reshape(a.shape)
    ov, chance = study.top_overlap(a, b)
    assert abs(ov - chance) < 0.05
    assert abs(study.rank_agreement(a, b)[0]) < 0.1


def test_empty_selection_gives_nan():
    a = -np.ones((5, 5))
    assert np.isnan(study.top_overlap(a, a)[0])


def test_summarise_covers_every_pair_and_reference_0():
    rng = np.random.default_rng(1)
    base = rng.normal(size=(3, 20, 20))
    maps = {k: base + 0.1 * k * rng.normal(size=base.shape) for k in range(4)}
    s = study.summarise(maps, [0, 1, 2, 3])
    assert len(s['pairs']) == 6 and len(s['vs_reference_0']) == 3
    assert 0 < s['all_pairs_median']['spearman'] <= 1
    # agreement falls as the perturbation grows
    vs0 = {p['b']: p['spearman'] for p in s['vs_reference_0']}
    assert vs0[1] > vs0[3]


def test_runner_builds_a_maps_only_study_command_in_scratch(tmp_path):
    pipeline = runner.load_pipeline()
    cfg = {'python': 'python', 'data': '/data', 'common_args': '--completeness-sample 64'}
    ds = {'name': 'x_logit', 'dn': 'x', 'out': str(tmp_path / 'src'), 'extra': '--attribution-mode logit',
          'variants': [{'tag': 'rs_bw1_r3', 'args': '--activation-bin-width 1'}]}
    scratch = str(tmp_path / 'scratch')
    dst = pipeline.split_dir(dict(ds, out=os.path.join(scratch, 'trees')), 0)
    with pytest.raises(RuntimeError):          # no model in the scratch copy: would retrain
        runner.study_command(pipeline, cfg, ds, 0, 3, scratch, '0,1', 0)
    os.makedirs(dst)
    for f in runner.MODEL_FILES:
        open(os.path.join(dst, f), 'w').close()
    cmd, src, out_dst = runner.study_command(pipeline, cfg, ds, 0, 3, scratch, '0,1', 10)
    assert out_dst == dst and src.startswith(str(tmp_path / 'src'))
    assert cmd[1].endswith('ig_reference_study.py') and '--max-images' in cmd
    rest = cmd[cmd.index('--') + 1:]
    assert rest[:2] == ['-b', '0'] and '--attribution-mode' in rest and 'logit' in rest
    assert rest[rest.index('-r') + 1] == os.path.dirname(dst)      # writes only to scratch
    assert rest[rest.index('--step') + 1] == 'saliency'
