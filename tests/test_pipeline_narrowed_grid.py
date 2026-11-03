"""pipeline.py dataset keys sal_directions / sal_strategies / metrics / priority (2026-10-21, bloodmnist_ovr)."""
import importlib.util
import json
import os

ROOT = os.path.join(os.path.dirname(__file__), '..')
spec = importlib.util.spec_from_file_location('pipeline', os.path.join(ROOT, 'scripts', 'pipeline.py'))
pipeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)

VARIANTS = [{'tag': 'rs_bw1_r3', 'args': ''}]


def ds(name='x', **kw):
    return dict({'name': name, 'dn': 'x', 'out': f'/tmp/{name}', 'stages': ['main'], 'splits': [0],
                 'variants': VARIANTS}, **kw)


def srfamap_conds(jobs):
    return [j.name for j in jobs if j.kind == 'cond' and pipeline.is_srfamap_cond(j.name)]


def test_defaults_build_the_full_srfamap_grid_and_metrics():
    jobs = pipeline.build_jobs(ds(), {})
    assert len(srfamap_conds(jobs)) == 2 * 4 * 5
    assert any(j.kind == 'metrics' for j in jobs)


def test_kar_only_three_strategies_no_metrics():
    jobs = pipeline.build_jobs(ds(sal_directions=['KAR'], metrics=False,
                                  sal_strategies=['postop', 'random-control', 'least-attributed']), {})
    assert srfamap_conds(jobs) == [f'keep_{s}_p{p}' for s in ('postop', 'random-control', 'least-attributed')
                                   for p in pipeline.SHARES]
    assert not any(j.kind == 'metrics' for j in jobs)
    # the RFAM arm is untouched (its results are seeded into the tree, so those jobs are done)
    assert sum(1 for j in jobs if j.kind == 'cond' and '_rfam' in j.name) == 90


def test_priority_dataset_takes_every_slot_first():
    sched = pipeline.Scheduler.__new__(pipeline.Scheduler)
    sched.running, sched.adopted, sched.jobs = {}, {}, []
    a, b = ds('a'), ds('b', priority=1)
    jobs = [j for j in pipeline.build_jobs(a, {}) + pipeline.build_jobs(b, {}) if j.kind == 'cond'][:200]
    out = sched._interleave(jobs, 'cond')
    n_b = sum(1 for j in jobs if j.ds['name'] == 'b')
    assert {j.ds['name'] for j in out[:n_b]} == {'b'}
    # without a priority the two still alternate
    b['priority'] = 0
    out = sched._interleave(jobs, 'cond')
    assert [j.ds['name'] for j in out[:4]] == ['a', 'b', 'a', 'b']


def test_bloodmnist_ovr_entry():
    cfg = json.load(open(os.path.join(ROOT, 'scripts', 'pipeline_v3.json'), encoding='utf-8'))
    names = [d['name'] for d in cfg['datasets']]
    e = cfg['datasets'][names.index('bloodmnist_ovr')]
    assert '--attribution-mode ovr_margin' in e['extra'] and 'occlusion' not in e
    assert e['priority'] == 1 and e['metrics'] is False and e['sal_directions'] == ['KAR']
    assert len(srfamap_conds(pipeline.build_jobs(dict(e, splits=[0]), cfg))) == 15
