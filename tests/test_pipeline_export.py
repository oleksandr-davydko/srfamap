"""pipeline.py --export-jobs: every job of a config as JSON, for running them with another queue."""
import json
import os

from experiments.common import pipeline  # noqa: E402


def cfg_for(tmp_path):
    return {'python': 'python3', 'data': str(tmp_path / 'data'), 'repo': str(tmp_path), 'log_dir': str(tmp_path / 'logs'),
            'gpus': {'compute': [0, 1], 'metrics': [1]}, 'max_runtime_s': {'metrics': 43200},
            'datasets': [{'name': 'x', 'dn': 'x', 'out': str(tmp_path / 'out'), 'stages': ['main'], 'splits': [0, 1],
                          'variants': [{'tag': 'rs_bw1_r3', 'args': ''}], 'sal_directions': ['KAR']}]}


def export(tmp_path, cfg):
    s = pipeline.Scheduler(cfg, dry_run=True)
    path = str(tmp_path / 'jobs.json')
    pipeline.export_jobs(s, path)
    return s, json.load(open(path))['jobs']


def test_export_round_trips_every_job(tmp_path):
    s, jobs = export(tmp_path, cfg_for(tmp_path))
    assert [e['key'] for e in jobs] == [j.key for j in sorted(s.jobs, key=lambda j: j.priority(j.ds_index))]
    assert [e['seq'] for e in jobs] == list(range(len(jobs)))
    by_key = {j.key: j for j in s.jobs}
    for e in jobs:
        j = by_key[e['key']]
        assert e['done_files'] == list(j.done_files) and e['done'] is False
        assert [d['key'] for d in e['deps']] == [f'x/{j.split}/{a}' for a in j.after]
        assert e['mem_mib'] == j.mem() and e['kind'] == j.kind
        assert '{gpu}' in e['argv'] and e['argv'][e['argv'].index('-d') + 1] == '{gpu}'
        assert e['gpus'] == ([1] if j.kind == 'metrics' else [0, 1])


def test_runtime_limits_and_base_commands(tmp_path):
    _, jobs = export(tmp_path, cfg_for(tmp_path))
    base = next(e for e in jobs if e['kind'] == 'base')
    assert '--skip-roar' in base['argv'] and '--regenerate-saliency' in base['argv_trained']
    assert len(base['trained_files']) == 4
    assert next(e for e in jobs if e['kind'] == 'metrics')['max_runtime_s'] == 43200
    assert next(e for e in jobs if e['kind'] == 'cond')['max_runtime_s'] == 3600


def test_done_reflects_disk_and_pruned_markers(tmp_path):
    cfg = cfg_for(tmp_path)
    s = pipeline.Scheduler(cfg, dry_run=True)
    cond = next(j for j in s.jobs if j.kind == 'cond')
    for f in cond.done_files:
        os.makedirs(os.path.dirname(f), exist_ok=True)
        open(f + '.pruned', 'w').close()
    _, jobs = export(tmp_path, cfg)
    assert next(e for e in jobs if e['key'] == cond.key)['done'] is True
