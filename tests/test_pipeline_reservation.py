"""pipeline.Scheduler.run reservation (2026-11-17): a heavy job blocked only by its per-kind cap
(max_per_gpu_by_kind) must not reserve a GPU, or that GPU idles for every other job. On the GPU server two
queued maps_ctrl jobs (maps cap 1 per GPU, already reached on gpus 2 and 3) held both GPUs once
max_heavy_per_gpu went 1 -> 3: 24 jobs ran instead of ~41."""

from experiments.common import pipeline  # noqa: E402


class _Stop(Exception):
    pass


class _Proc:
    def poll(self):
        return None


def one_cycle(monkeypatch, running_kinds, ready_kinds, cfg_extra=None):
    """Run one scheduling cycle. running_kinds: {gpu: [kind, ...]} already running;
    ready_kinds: kinds of the queued jobs, in priority order. Returns [(kind, gpu)] launched."""
    ds = {'name': 'x', 'out': '/nonexistent', 'mem': {'maps': 4500, 'cond': 600}}
    cfg = dict({'gpus': {'compute': [0, 1, 2, 3], 'metrics': [0, 1, 2, 3]}, 'data': '.',
                'budget_mib': 14500, 'max_jobs_per_gpu': 8, 'max_total_jobs': 41,
                'max_heavy_per_gpu': 3, 'max_per_gpu_by_kind': {'cond': 8, 'maps': 1}}, **(cfg_extra or {}))
    s = pipeline.Scheduler.__new__(pipeline.Scheduler)
    s.cfg, s.jobs, s.adopted, s.failed, s.stop = cfg, [], {}, set(), False
    s.running = {}
    n = 0
    for gpu, kinds in running_kinds.items():
        for kind in kinds:
            j = pipeline.Job(ds, n, kind, f'{kind}_{n}', [], ['/nonexistent'])
            s.running[j.key] = (j, _Proc(), gpu, 1e18, None)   # start in the future: no timeout
            n += 1
    ready = [pipeline.Job(ds, 100 + i, k, f'{k}_r{i}', [], ['/nonexistent']) for i, k in enumerate(ready_kinds)]
    s.jobs = ready + [j for j, *_ in s.running.values()]
    launched = []
    monkeypatch.setattr(s, 'candidates', lambda now: list(ready), raising=False)
    def launch(job, gpu):
        launched.append((job.kind, gpu))
        s.running[job.key] = (job, _Proc(), gpu, 1e18, None)

    monkeypatch.setattr(s, 'launch', launch, raising=False)
    for name in ('event', 'adopt_survivors', 'reap_adopted', 'prune_caches', 'save_running', 'write_status'):
        monkeypatch.setattr(s, name, lambda *a, **k: None, raising=False)
    monkeypatch.setattr(pipeline, 'disk_free_gb', lambda path: 100.0)
    monkeypatch.setattr(pipeline, 'gpu_free_mib', lambda cfg=None: {g: 16000 for g in range(4)})
    monkeypatch.setattr(pipeline.signal, 'signal', lambda *a: None)

    def stop(_s):
        raise _Stop

    monkeypatch.setattr(pipeline.time, 'sleep', stop)
    try:
        s.run()
    except _Stop:
        pass
    return launched


def test_kind_capped_heavy_job_reserves_no_gpu(monkeypatch):
    # gpus 2/3 already run one maps job each (cap 1); gpus 0/1 are full of conditions.
    running = {0: ['cond'] * 8, 1: ['cond'] * 8, 2: ['maps', 'cond'], 3: ['maps', 'cond']}
    launched = one_cycle(monkeypatch, running, ['maps'] + ['cond'] * 10)
    assert ('maps', 2) not in launched and ('maps', 3) not in launched
    on = {g: sum(1 for k, gg in launched if gg == g and k == 'cond') for g in (2, 3)}
    # Before the fix the maps job held one of gpus 2/3 and no condition started there.
    assert on[2] > 0 and on[3] > 0, launched


def test_heavy_job_that_does_not_fit_still_reserves(monkeypatch):
    # Memory, not the per-kind cap, blocks this maps job everywhere: the reservation keeps the
    # GPU closest to fitting free of conditions, as before.
    running = {g: ['cond'] * 7 for g in range(4)}
    launched = one_cycle(monkeypatch, running, ['maps'] + ['cond'] * 8,
                         cfg_extra={'max_per_gpu_by_kind': {'cond': 8}, 'budget_mib': 8000})
    assert not any(k == 'maps' for k, _ in launched)
    gpus_with_cond = {g for k, g in launched if k == 'cond'}
    assert len(gpus_with_cond) == 3, launched
