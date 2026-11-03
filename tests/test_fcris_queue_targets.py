"""scripts/fcris_queue.py targets(): which metrics files get their misclassified rows recomputed (2026-11-02)."""
import datetime as dt
import importlib.util
import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), '..')
sys.path.insert(0, os.path.join(ROOT, 'scripts'))
spec = importlib.util.spec_from_file_location('fcris_queue', os.path.join(ROOT, 'scripts', 'fcris_queue.py'))
fcris_queue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fcris_queue)

VUONG = {'tag': 'vuong_p7', 'args': '--activation-method vuong', 'cache_kind': 'binary'}


def test_full_positive_vuong_files_are_targets_like_the_variants(tmp_path):
    ds = {'name': 'x', 'dn': 'x', 'out': str(tmp_path), 'splits': [0, 1],
          'variants': [{'tag': 'rs_bw1_r3', 'args': ''}],
          'full_positive': {'rfam_variants': [VUONG], 'metrics': False}}
    cfg = {'datasets': [ds], 'log_dir': str(tmp_path / 'logs')}
    for split in (0, 1):
        d = tmp_path / 'x' / str(split)
        d.mkdir(parents=True)
        for tag in ('rs_bw1_r3', 'vuong_p7', 'vuong_p7_neg', 'vuong_p7_zero'):
            (d / f'faithfulness_{tag}.csv').write_text('x')
    (tmp_path / 'x' / '1' / 'fcris_pred_vuong_p7.csv').write_text('x')          # already recomputed
    jobs = fcris_queue.targets(cfg, dt.datetime(2026, 11, 1, 10, 1, 6))         # no logs: written before
    got = sorted((j.split, j.name, tuple(j.args), j.variant['tag']) for j in jobs)
    assert got == sorted(
        [(s, 'metrics_rs_bw1_r3', ('--step', 'metrics'), 'rs_bw1_r3') for s in (0, 1)]
        + [(0, 'metrics_vuong_p7', ('--step', 'metrics'), 'vuong_p7')]
        + [(s, f'metrics_ctrl_vuong_p7_{c}', ('--step', 'metrics', '--activation-rank', c), 'vuong_p7')
           for s in (0, 1) for c in ('neg', 'zero')])
    # the Vuong units run with the variant's own arguments
    v = next(j for j in jobs if j.name == 'metrics_vuong_p7')
    assert '--activation-method' in fcris_queue.unit_command(dict(cfg, python='python', data='/d'), v, 0)
