"""pipeline.py dataset keys sal_directions / sal_strategies / metrics / priority, and the job
selection of the thesis config (shares, exclude_conds, control_keep, cond_keep, seeded)."""
import json
import os

ROOT = os.path.join(os.path.dirname(__file__), '..')
from experiments.common import pipeline  # noqa: E402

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


def thesis_jobs(monkeypatch, name, trained=True):
    monkeypatch.setattr(pipeline, 'model_trained', lambda d: trained)
    cfg = json.load(open(os.path.join(ROOT, 'experiments', 'common', 'pipeline_thesis.json'), encoding='utf-8'))
    e = next(d for d in cfg['datasets'] if d['name'] == name)
    return pipeline.build_jobs(dict(e, splits=[0]), cfg)


def test_thesis_base_tree_grid(monkeypatch):
    jobs = thesis_jobs(monkeypatch, 'liver_logit_cv5')
    conds = [j.name for j in jobs if j.kind == 'cond']
    assert len(jobs) == 174 and len(conds) == 165
    assert {j.stage for j in jobs} == {'main'}            # controls_with_main
    assert len(srfamap_conds(jobs)) == 2 * 3 * 6           # KAR/ROAR x 3 strategies x 10-100%
    assert sum('_rs_bw1_r3_' in c and '_rfamzero_' not in c for c in conds) == 3 * 2 * 3 * 5   # no 100%
    assert sum('_vuong_p7_' in c and '_rfamzero_' not in c for c in conds) == 3 * 2 * 3        # 100% only
    assert sum(c.startswith('keep_occ_') for c in conds) == 3 * 5 and not any('_occ_' in c and '_p100' in c
                                                                              for c in conds)
    assert sorted(c for c in conds if '_rfamzero_' in c) == sorted(
        [f'keep_rfamzero_rs_bw1_r3_{s}_p10' for s in pipeline.RFAM_STRATEGIES]
        + [f'keep_rfamzero_vuong_p7_{s}_p100' for s in pipeline.RFAM_STRATEGIES])
    assert not any('_rfamneg_' in c for c in conds)
    assert sorted(j.name for j in jobs if j.kind == 'metrics') == ['metrics_rs_bw1_r3', 'metrics_smm',
                                                                   'metrics_vuong_p7']


def test_thesis_side_entries(monkeypatch):
    iso = thesis_jobs(monkeypatch, 'liver_logit_iso_cv5')
    assert sorted(j.name for j in iso if j.kind == 'cond') == sorted(
        f'keep_{s}_p{p}' for s in pipeline.RFAM_STRATEGIES for p in (10, 100))
    assert '--isolate-feature rank1' in ' '.join(pipeline.command(iso[0], {'python': 'py', 'data': 'd'}, 0))
    rand = thesis_jobs(monkeypatch, 'liver_logit_rand_cv5')
    assert [j.name for j in rand] == ['base', 'keep_postop_p10']
    gl64 = thesis_jobs(monkeypatch, 'liver_masked_gl64_cv5')
    assert sorted(j.name for j in gl64 if j.kind == 'cond') == [
        'keep_postop_p10', 'keep_postop_p100', 'keep_rfam1_rs_bw1_r3_postop_p10', 'keep_rfam1_vuong_p7_postop_p100']


def test_seeded_entry_without_a_copied_model_gets_no_jobs(monkeypatch):
    assert thesis_jobs(monkeypatch, 'liver_logit_rand_cv5', trained=False) == []
    assert len(thesis_jobs(monkeypatch, 'liver_logit_cv5', trained=False)) == 174   # not seeded: trains
