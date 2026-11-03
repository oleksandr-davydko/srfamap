"""scripts/ig_steps_study.py statistics and the --study steps command of
scripts/run_ig_reference_study.py (32 vs 128 IG steps, 2026-10-31)."""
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


study = load('ig_steps_study')
runner = load('run_ig_reference_study')


def test_identical_maps_agree_fully_and_shuffled_ones_near_chance():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(200, 200))
    for q in study.SHARES:
        ov, jac, chance = study.top_agreement(a, a, q)
        assert ov == 1.0 and jac == 1.0 and chance == pytest.approx(q / 100, rel=0.05)
    pear, spear, sign, change = study.map_agreement(a, a)
    assert pear == pytest.approx(1.0) and spear == pytest.approx(1.0) and sign == 1.0 and change == 0.0
    b = rng.permutation(a.reshape(-1)).reshape(a.shape)
    ov, jac, chance = study.top_agreement(a, b, 10)
    assert abs(ov - chance) < 0.05 and jac < ov
    assert abs(study.map_agreement(a, b)[1]) < 0.1


def test_empty_selection_gives_nan():
    a = -np.ones((5, 5))
    assert all(np.isnan(v) for v in study.top_agreement(a, a, 10))


def test_compare_records_every_image_and_agreement_falls_with_noise():
    rng = np.random.default_rng(1)
    base = rng.normal(size=(4, 30, 30))
    maps = {32: base, 64: base + 0.05 * rng.normal(size=base.shape), 128: base + 1.0 * rng.normal(size=base.shape)}
    near, far = study.compare(maps, 32, 64), study.compare(maps, 32, 128)
    assert len(near) == len(far) == 4
    m_near, m_far = study.medians(near), study.medians(far)
    assert m_near['top10_overlap'] > m_far['top10_overlap']
    assert m_near['pearson'] > m_far['pearson'] and m_near['relative_change'] < m_far['relative_change']


def test_runner_builds_a_steps_study_command(tmp_path):
    pipeline = runner.load_pipeline()
    cfg = {'python': 'python', 'data': '/data', 'common_args': '--completeness-sample 64'}
    ds = {'name': 'x_logit', 'dn': 'x', 'out': str(tmp_path / 'src'), 'extra': '--attribution-mode logit',
          'variants': [{'tag': 'rs_bw1_r3', 'args': '--activation-bin-width 1'}]}
    scratch = str(tmp_path / 'scratch')
    dst = pipeline.split_dir(dict(ds, out=os.path.join(scratch, 'trees')), 0)
    os.makedirs(dst)
    for f in runner.MODEL_FILES:
        open(os.path.join(dst, f), 'w').close()
    cmd, _, _ = runner.study_command(pipeline, cfg, ds, 0, 3, scratch, '0', 0, 'steps', '32,128')
    assert cmd[1].endswith('ig_steps_study.py') and cmd[cmd.index('--steps') + 1] == '32,128'
    assert '--references' not in cmd[:cmd.index('--')]
    rest = cmd[cmd.index('--') + 1:]
    assert rest[rest.index('--step') + 1] == 'saliency' and rest[rest.index('-r') + 1] == os.path.dirname(dst)
    # the reference study is unchanged by default
    cmd, _, _ = runner.study_command(pipeline, cfg, ds, 0, 3, scratch, '0,1', 0)
    assert cmd[1].endswith('ig_reference_study.py')
