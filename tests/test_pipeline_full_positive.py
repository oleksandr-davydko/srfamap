"""pipeline.py dataset key "full_positive" and its held stage 'fullpos' (2026-10-25)."""
import os

from experiments.common import pipeline  # noqa: E402

VUONG = {'tag': 'vuong_p7', 'args': '--activation-method vuong', 'cache_kind': 'binary'}


def ds(tmp, **kw):
    return dict({'name': 'x', 'dn': 'x', 'out': str(tmp), 'stages': ['main'], 'splits': [0],
                 'variants': [{'tag': 'rs_bw1_r3', 'args': ''}],
                 'full_positive': {'strategies': ['postop', 'random-control', 'least-attributed'],
                                   'rfam_variants': [VUONG]}}, **kw)


def test_full_positive_builds_srfamap_and_vuong_p100_kar_in_its_own_stage(tmp_path):
    jobs = [j for j in pipeline.build_jobs(ds(tmp_path), {}) if j.stage == 'fullpos']
    names = [j.name for j in jobs]
    assert names == (['keep_postop_p100', 'keep_random-control_p100', 'keep_least-attributed_p100', 'maps_vuong_p7']
                     + [f'keep_rfam1_vuong_p7_{s}_p100' for s in ('postop', 'random-control', 'least-attributed')]
                     + ['metrics_vuong_p7'])
    srfa = jobs[0]
    assert srfa.args[-5:] == ['--roar-sign', 'postop', '--roar-percent', '100', '--roar-invert'] and srfa.after == ('base',)
    vuong = jobs[-2]
    assert vuong.variant is VUONG and vuong.after == ('base', 'maps_vuong_p7')
    assert '--activation-rank' in vuong.args and '--roar-map' in vuong.args
    # the extra variant gets no grid: nothing of it in the main stage (its metrics run in 'fullpos')
    main = pipeline.build_jobs(ds(tmp_path), {})
    assert not any('vuong' in j.name for j in main if j.stage == 'main')
    assert pipeline.is_srfamap_cond('keep_postop_p100') and not pipeline.is_srfamap_cond(vuong.name)


def test_full_positive_ranks_default_to_rank_1_and_add_rank_2_and_3(tmp_path):
    STRATS = ('postop', 'random-control', 'least-attributed')
    default = [j for j in pipeline.build_jobs(ds(tmp_path), {}) if j.stage == 'fullpos']
    assert [j.name for j in default if 'rfam' in j.name] == [f'keep_rfam1_vuong_p7_{s}_p100' for s in STRATS]
    fp = {'strategies': list(STRATS), 'rfam_variants': [VUONG], 'ranks': [1, 2, 3]}
    jobs = [j for j in pipeline.build_jobs(ds(tmp_path, full_positive=fp), {}) if j.stage == 'fullpos']
    rfam = [j for j in jobs if j.kind == 'cond' and 'rfam' in j.name]
    assert [j.name for j in rfam] == [f'keep_rfam{r}_vuong_p7_{s}_p100' for r in (1, 2, 3) for s in STRATS]
    for j, (r, s) in zip(rfam, [(r, s) for r in (1, 2, 3) for s in STRATS]):
        assert j.args[j.args.index('--activation-rank') + 1] == str(r)
        assert j.args[-5:] == ['--roar-sign', s, '--roar-percent', '100', '--roar-invert']
        assert j.after == ('base', 'maps_vuong_p7') and j.variant is VUONG
    # one map job either way, and nothing else changes
    assert [j.name for j in jobs if j.kind == 'maps'] == ['maps_vuong_p7']
    assert [j.name for j in jobs if 'rfam' not in j.name] == [j.name for j in default if 'rfam' not in j.name]


def test_full_positive_control_ranks_get_their_own_map_job(tmp_path):
    STRATS = ('postop', 'random-control', 'least-attributed')
    fp = {'strategies': list(STRATS), 'rfam_variants': [VUONG], 'ranks': [1, 2, 3, 'neg', 'zero']}
    jobs = [j for j in pipeline.build_jobs(ds(tmp_path, full_positive=fp), {}) if j.stage == 'fullpos']
    assert [j.name for j in jobs if j.kind == 'maps'] == ['maps_vuong_p7', 'maps_ctrl_vuong_p7']
    ctrl_maps = next(j for j in jobs if j.name == 'maps_ctrl_vuong_p7')
    assert ctrl_maps.args[-2:] == ['--activation-rank', 'neg'] and ctrl_maps.after == ('base',)
    assert ctrl_maps.done_files == pipeline.control_cache_files(pipeline.split_dir(ds(tmp_path), 0), VUONG)
    for c in ('neg', 'zero'):
        conds = [j for j in jobs if j.name.startswith(f'keep_rfam{c}_')]
        assert [j.name for j in conds] == [f'keep_rfam{c}_vuong_p7_{s}_p100' for s in STRATS]
        for j in conds:
            assert j.args[j.args.index('--activation-rank') + 1] == c
            assert j.after == ('base', 'maps_ctrl_vuong_p7')
            assert pipeline.is_control_cond(j.name)
    assert len({j.key for j in jobs}) == len(jobs)
    # numeric ranks only: no control map job
    fp['ranks'] = [1, 2, 3]
    jobs = pipeline.build_jobs(ds(tmp_path, full_positive=fp), {})
    assert not any(j.name == 'maps_ctrl_vuong_p7' for j in jobs)


def test_full_positive_variants_get_xai_metrics_and_optionally_control_metrics(tmp_path):
    STRATS = ('postop', 'random-control', 'least-attributed')
    fp = {'strategies': list(STRATS), 'rfam_variants': [VUONG], 'ranks': [1, 2, 3, 'neg', 'zero']}
    jobs = [j for j in pipeline.build_jobs(ds(tmp_path, full_positive=fp), {}) if j.stage == 'fullpos']
    split = pipeline.split_dir(ds(tmp_path), 0)
    metrics = [j for j in jobs if j.kind == 'metrics']
    assert [j.name for j in metrics] == ['metrics_vuong_p7']
    m = metrics[0]
    assert m.args == ['--step', 'metrics'] and m.variant is VUONG and m.after == ('base', 'maps_vuong_p7')
    assert m.done_files == [f'{split}/faithfulness_vuong_p7.csv']
    fp['control_metrics'] = True
    jobs = [j for j in pipeline.build_jobs(ds(tmp_path, full_positive=fp), {}) if j.stage == 'fullpos']
    ctrl = [j for j in jobs if j.kind == 'metrics' and j.name.startswith('metrics_ctrl_')]
    assert [j.name for j in ctrl] == ['metrics_ctrl_vuong_p7_neg', 'metrics_ctrl_vuong_p7_zero']
    for j, c in zip(ctrl, ('neg', 'zero')):
        assert j.args == ['--step', 'metrics', '--activation-rank', c] and j.after == ('base', 'maps_ctrl_vuong_p7')
        assert j.done_files == [f'{split}/faithfulness_vuong_p7_{c}.csv']
    assert len({j.key for j in jobs}) == len(jobs)
    # numeric ranks only: no control metrics even when asked; "metrics": false drops the variant's metrics
    fp.update(ranks=[1, 2, 3], metrics=False)
    jobs = pipeline.build_jobs(ds(tmp_path, full_positive=fp), {})
    assert not any(j.kind == 'metrics' and 'vuong' in j.name for j in jobs)


def test_full_positive_shares_add_sliding_shares_for_the_rfam_variants_only(tmp_path):
    STRATS = ('postop', 'random-control', 'least-attributed')
    RANKS = (1, 2, 3, 'neg', 'zero')
    fp = {'strategies': list(STRATS), 'rfam_variants': [VUONG], 'ranks': list(RANKS)}
    p100 = [j for j in pipeline.build_jobs(ds(tmp_path, full_positive=fp), {}) if j.stage == 'fullpos']
    fp['shares'] = [100, 10, 30, 50, 70, 90]
    jobs = [j for j in pipeline.build_jobs(ds(tmp_path, full_positive=fp), {}) if j.stage == 'fullpos']
    rfam = [j for j in jobs if j.kind == 'cond' and 'rfam' in j.name]
    # share by share in the listed order: the p100 conditions keep their place at the front
    assert [j.name for j in rfam] == [f'keep_rfam{r}_vuong_p7_{s}_p{p}'
                                      for p in fp['shares'] for r in RANKS for s in STRATS]
    for j in rfam:
        p = j.name.rsplit('_p', 1)[1]
        r = j.args[j.args.index('--activation-rank') + 1]
        assert j.args[-5:] == ['--roar-sign', j.args[-4], '--roar-percent', p, '--roar-invert']
        assert j.after == ('base', 'maps_ctrl_vuong_p7' if r in ('neg', 'zero') else 'maps_vuong_p7')
    # SRFAMap, map and metrics jobs are those of the p100-only run
    assert [j.name for j in jobs if 'rfam' not in j.name] == [j.name for j in p100 if 'rfam' not in j.name]
    assert len({j.key for j in jobs}) == len(jobs)


def test_full_positive_roar_adds_the_100_share_only_for_srfamap_and_the_rfam_variants(tmp_path):
    STRATS = ('postop', 'random-control', 'least-attributed')
    RANKS = (1, 2, 3, 'neg', 'zero')
    fp = {'strategies': list(STRATS), 'rfam_variants': [VUONG], 'ranks': list(RANKS), 'shares': [100, 10]}
    kar = [j for j in pipeline.build_jobs(ds(tmp_path, full_positive=fp), {}) if j.stage == 'fullpos']
    assert not any(j.name.startswith('retrained_') for j in kar)
    fp['roar'] = True
    jobs = [j for j in pipeline.build_jobs(ds(tmp_path, full_positive=fp), {}) if j.stage == 'fullpos']
    roar = [j for j in jobs if j.name.startswith('retrained_')]
    assert [j.name for j in roar] == ([f'retrained_{s}_p100' for s in STRATS]
                                      + [f'retrained_rfam{r}_vuong_p7_{s}_p100' for r in RANKS for s in STRATS])
    for j in roar:
        assert '--roar-invert' not in j.args and j.args[-2:] == ['--roar-percent', '100'] and j.stage == 'fullpos'
    assert roar[0].after == ('base',) and pipeline.is_srfamap_cond(roar[0].name)
    assert roar[3].after == ('base', 'maps_vuong_p7') and roar[-1].after == ('base', 'maps_ctrl_vuong_p7')
    assert pipeline.is_control_cond(roar[-1].name)
    # the KAR jobs are untouched and the ROAR ones take new keys
    assert [(j.name, j.args) for j in jobs if j not in roar] == [(j.name, j.args) for j in kar]
    assert len({j.key for j in jobs}) == len(jobs)


def test_pruned_rfam_caches_are_rebuilt_once_by_the_map_job_for_new_fullpos_conditions(tmp_path):
    fp = {'strategies': ['postop'], 'rfam_variants': [VUONG], 'ranks': [1, 2, 3, 'neg', 'zero'], 'roar': True}
    d = ds(tmp_path, stages=[], full_positive=fp)
    split = pipeline.split_dir(d, 0)
    os.makedirs(f'{split}/maps')
    for f in ('weights.pth', 'test.json', 'features_cache.pt', 'test_features_cache.pt'):
        open(f'{split}/{f}', 'w').write('x')
    for t in ('train', 'dev', 'test'):
        open(f'{split}/maps/{t}_saliency_raw.npy', 'w').write('x')
    sched = pipeline.Scheduler.__new__(pipeline.Scheduler)
    sched.cfg, sched.running, sched.adopted, sched.failed = {}, {}, {}, set()
    sched.log_dir = str(tmp_path)
    sched.event = lambda msg: None
    sched.jobs = pipeline.build_jobs(d, {})
    for j in sched.jobs:
        j.ds_index, j.not_before = 0, 0.0
    sched.by_key = {j.key: j for j in sched.jobs}
    maps = {j.name: j for j in sched.jobs if j.kind == 'maps'}
    files = maps['maps_vuong_p7'].done_files + maps['maps_ctrl_vuong_p7'].done_files
    for f in files:                                          # test caches kept, train/dev pruned
        open(f if os.path.basename(f).startswith('test_') else f + '.pruned', 'w').write('x')
    assert all(j.done() for j in maps.values())
    sched.pruned = {('x', 0, 'vuong_p7'), ('x', 0, 'vuong_p7 controls')}
    names = {j.name for j in sched.candidates(now=1e12)}
    assert set(maps) <= names and not any('_rfam' in n for n in names)   # maps first, conditions wait
    assert not any(os.path.exists(f + '.pruned') for f in files)
    assert not sched.pruned
    for f in files:                                          # rebuilt: conditions go, nothing dropped again
        open(f, 'w').write('x')
    names = {j.name for j in sched.candidates(now=1e12)}
    assert 'retrained_rfam1_vuong_p7_postop_p100' in names and 'retrained_rfamzero_vuong_p7_postop_p100' in names


def test_controls_stage_can_be_kar_only_without_metrics(tmp_path):
    full = [j for j in pipeline.build_jobs(ds(tmp_path, stages=['main', 'controls']), {}) if j.stage == 'controls']
    assert len([j for j in full if j.kind == 'cond']) == 60
    assert [j.name for j in full if j.kind == 'metrics'] == ['metrics_ctrl_rs_bw1_r3_neg', 'metrics_ctrl_rs_bw1_r3_zero']
    jobs = [j for j in pipeline.build_jobs(ds(tmp_path, stages=['main', 'controls'], control_directions=['KAR'],
                                              control_metrics=False), {}) if j.stage == 'controls']
    assert [j.name for j in jobs if j.kind == 'maps'] == ['maps_ctrl_rs_bw1_r3']
    conds = [j for j in jobs if j.kind == 'cond']
    assert [j.name for j in conds] == [j.name for j in full if j.kind == 'cond' and j.name.startswith('keep_')]
    assert len(conds) == 30 and all(j.args[-1] == '--roar-invert' for j in conds)
    assert not any(j.kind == 'metrics' for j in jobs)


def test_full_positive_caches_are_pruned_once_their_p100_conditions_are_done(tmp_path):
    STRATS = ('postop', 'random-control', 'least-attributed')
    fp = {'strategies': list(STRATS), 'rfam_variants': [VUONG], 'ranks': [1, 2, 3, 'neg', 'zero']}
    d = ds(tmp_path, stages=[], full_positive=fp)
    sched = pipeline.Scheduler.__new__(pipeline.Scheduler)
    sched.cfg, sched.running, sched.adopted, sched.failed = {'prune_caches': True}, {}, {}, set()
    sched.log_dir = str(tmp_path)
    sched.event = lambda msg: None
    sched.jobs = pipeline.build_jobs(d, {})
    split = pipeline.split_dir(d, 0)
    os.makedirs(f'{split}/maps')
    ranks = [f'{split}/maps/{t}_activation_rank{r}_vuong_p7_binary.npy' for t in ('train', 'dev', 'test') for r in (1, 2, 3)]
    ctrls = pipeline.control_cache_files(split, VUONG)
    for f in ranks + ctrls:
        open(f, 'w').write('x')

    def finish(prefix):
        for s in STRATS:
            os.makedirs(f'{split}/{prefix}_vuong_p7_{s}_p100', exist_ok=True)
            open(f'{split}/{prefix}_vuong_p7_{s}_p100/test.json', 'w').write('{}')

    for r in (1, 2):
        finish(f'keep_rfam{r}')
    sched.prune_caches()                                     # rank 3 still to run: nothing goes
    assert all(os.path.exists(f) for f in ranks + ctrls)
    finish('keep_rfam3')
    sched.prune_caches()                                     # ranks done, controls not
    is_test = lambda f: os.path.basename(f).startswith('test_')
    assert not any(os.path.exists(f) for f in ranks if not is_test(f))
    assert all(os.path.exists(f + '.pruned') for f in ranks if not is_test(f))
    assert all(os.path.exists(f) for f in ranks if is_test(f))                # test caches stay
    assert all(os.path.exists(f) for f in ctrls)
    finish('keep_rfamneg')
    finish('keep_rfamzero')
    sched.prune_caches()
    assert [os.path.exists(f) for f in ctrls] == [is_test(f) for f in ctrls]
    # a pruned cache keeps its map job done
    assert next(j for j in sched.jobs if j.name == 'maps_ctrl_vuong_p7').done()


def test_fullpos_waits_for_main_and_does_not_unprune_while_held(tmp_path):
    # no main grid: the only 'main' job is the (unfinished) base pass, so 'fullpos' is held and
    # its SRFAMap conditions are the only ones that could unprune the maps
    d = ds(tmp_path, stages=[])
    sched = pipeline.Scheduler.__new__(pipeline.Scheduler)
    sched.cfg, sched.running, sched.adopted, sched.failed = {}, {}, {}, set()
    sched.log_dir = str(tmp_path)
    sched.jobs = pipeline.build_jobs(d, {})
    for j in sched.jobs:
        j.ds_index, j.not_before = 0, 0.0
    sched.by_key = {j.key: j for j in sched.jobs}
    split = tmp_path / 'x' / '0' / 'maps'
    split.mkdir(parents=True)
    for t in ('train', 'dev'):
        (split / f'{t}_saliency_raw.npy.pruned').write_text('pruned')
    ready = sched.candidates(now=1e12)
    # main is pending, so nothing of the fullpos stage is ready and its pruned maps stay pruned
    assert not any(j.stage == 'fullpos' for j in ready)
    assert (split / 'train_saliency_raw.npy.pruned').exists()


def test_map_rebuild_does_not_hold_fullpos_and_vuong_runs_alongside(tmp_path):
    # trained model, SRFAMap train/dev maps missing: the base job is a map rebuild
    d = ds(tmp_path, stages=[])
    split = tmp_path / 'x' / '0'
    (split / 'maps').mkdir(parents=True)
    for f in ('weights.pth', 'test.json', 'features_cache.pt', 'test_features_cache.pt'):
        (split / f).write_text('x')
    sched = pipeline.Scheduler.__new__(pipeline.Scheduler)
    sched.cfg, sched.running, sched.adopted, sched.failed = {}, {}, {}, set()
    sched.log_dir = str(tmp_path)
    sched.jobs = pipeline.build_jobs(d, {})
    for j in sched.jobs:
        j.ds_index, j.not_before = 0, 0.0
    sched.by_key = {j.key: j for j in sched.jobs}
    names = {j.name for j in sched.candidates(now=1e12)}
    assert 'base' in names and 'maps_vuong_p7' in names          # rebuild and Vuong maps together
    assert 'keep_postop_p100' not in names                       # SRFAMap p100 waits for the maps
    # without a trained model the base job is real main work and still holds the stage
    (split / 'weights.pth').unlink()
    assert not any(j.stage == 'fullpos' for j in sched.candidates(now=1e12))
