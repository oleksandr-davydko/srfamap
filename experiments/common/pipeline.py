#!/usr/bin/env python3
"""Per-split job scheduler for the KAR/ROAR study: builds every job of a config (one per base
pass, map cache, retrain condition and metrics run) and runs them on the GPUs.

Every split flows through its own pipeline instead of waiting for the whole dataset:

    base   - features, base training, SRFAMap saliency maps (train/dev/test) and the IG
             completeness check (full pipeline with --skip-roar --skip-metrics; or, when a
             finished model exists but its maps are missing/stale, --step saliency
             --regenerate-saliency, which never retrains)
    maps   - per RFAM variant, the activation-rank caches 1-3 for train/dev/test
             (--step rfam). Built once, up front, so conditions only read caches.
    cond   - each KAR/ROAR retrain condition is its own job (select_jobs narrows the grid).
             They depend only on their split's maps, so a split's conditions start as soon
             as its maps exist and run in parallel with everything else.
    metrics- per variant, the XAI metrics (--step metrics), on the metrics GPU(s).

State lives on disk: a job is done when its output exists (stamped maps, rank caches,
<cond>/test.json, faithfulness_<variant>.csv), so the scheduler can be stopped and
restarted at any time and resumes where it left off. It never deletes results; it removes
a condition directory only when that directory has no test.json (an interrupted run).

Scheduling: each GPU has a memory budget; every job kind has a measured peak (config
"mem"), and a job starts on a GPU only if the sum of running estimates plus its own fits
the budget AND nvidia-smi reports at least that much free memory. Priority: maps, then
base, then conditions, each by dataset order and split, so a split's grid starts as soon
as possible while base passes keep the pipeline fed. A job that runs out of memory is put
back in the queue after a back-off; other failures are retried, then reported. No job
starts while the disk has less than min_free_disk_gb free.

Usage (on a Linux GPU machine, from the repository root):
    python -m experiments.common.pipeline --config experiments/common/pipeline_thesis.json            # run until done
    python -m experiments.common.pipeline --config experiments/common/pipeline_thesis.json --dry-run  # print the plan
    python -m experiments.common.pipeline --config experiments/common/pipeline_thesis.json \\
        --export-jobs jobs.json                                              # every job's command, runs nothing
Path values in the config may use ${SRFAMAP_REPO}, ${SRFAMAP_PYTHON}, ${SRFAMAP_RESULTS} and ${SRFAMAP_DATA};
unless set in the environment they default to the locations in experiments/paths.py.
Status: <log_dir>/status.txt (rewritten every cycle), events in <log_dir>/events.log,
one log per job under <log_dir>/<dataset>/<split>/.
"""
import argparse
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time

from experiments.paths import DATA, PYTHON, REPO, RESULTS

os.environ.setdefault('SRFAMAP_REPO', REPO)
os.environ.setdefault('SRFAMAP_PYTHON', PYTHON)
os.environ.setdefault('SRFAMAP_RESULTS', RESULTS)
os.environ.setdefault('SRFAMAP_DATA', DATA)

SHARES = [10, 30, 50, 70, 90]
SAL_STRATEGIES = ['postop', 'random-control', 'least-attributed', 'both']
RFAM_STRATEGIES = ['postop', 'random-control', 'least-attributed']
OOM_PATTERN = re.compile(r'MemoryError|CUDA out of memory|CUDA error: out of memory|CUBLAS_STATUS_ALLOC_FAILED')
KIND_RANK = {'maps': 0, 'base': 1, 'cond': 2, 'metrics': 3}
DEFAULT_MEM = {'base': 3300, 'maps': 3800, 'cond': 600, 'metrics': 2900}


def expand(path):
    return os.path.expanduser(os.path.expandvars(path))


class Job:
    def __init__(self, ds, split, kind, name, args, done_files, variant=None, cond_dir=None, after=(),
                 stage='main'):
        self.ds, self.split, self.kind, self.name = ds, split, kind, name
        self.args, self.done_files, self.variant, self.cond_dir = args, done_files, variant, cond_dir
        self.after = after          # names of jobs (same split) that must be done first
        self.stage = stage          # 'main' grid, or 'controls' (runs after all of main)
        self.attempts = 0
        self.not_before = 0.0       # back-off after OOM / failure

    @property
    def key(self):
        return f'{self.ds["name"]}/{self.split}/{self.name}'

    def done(self):
        # A train/dev map cache removed by prune_caches() leaves <file>.pruned: the job
        # that wrote it stays done.
        return all(os.path.exists(f) or os.path.exists(f + '.pruned') for f in self.done_files)

    def mem(self):
        mem = self.ds.get('mem', {})
        if self.name in mem:                # e.g. "maps_occlusion"
            return mem[self.name]
        if self.variant is not None:
            specific = mem.get(f'{self.kind}_{self.variant["tag"]}')
            if specific is not None:
                return specific
        return mem.get(self.kind, DEFAULT_MEM[self.kind])

    def priority(self, ds_index):
        # Kind first: every dataset's map builds and base passes go ahead of any condition,
        # so no dataset waits for another's grid. Conditions are then interleaved across
        # datasets by Scheduler.fair_share().
        return (KIND_RANK[self.kind], ds_index, self.split, self.order)


def model_trained(d):
    """The files that make a base job regenerate maps only, never retrain (see build_cli)."""
    return all(os.path.exists(f'{d}/{f}') for f in ('weights.pth', 'test.json', 'features_cache.pt',
                                                     'test_features_cache.pt'))


def split_dir(ds, split):
    # "tree" (2026-11-06): the folder under "out", default the entry's name. Training seeds come
    # from <tree>/<split>[/<condition>], so an entry named after a reported tree trains with its seeds.
    return f'{expand(ds["out"])}/{ds.get("tree", ds["name"])}/{split}'


def maps_files(d):
    return [f'{d}/maps/{t}_saliency_raw{x}' for t in ('train', 'dev', 'test') for x in ('.npy', '_meta.json')]


CONTROLS = ('neg', 'zero')


def kind_of_name(name):
    """A job's kind from its name (for adopted jobs, which carry no Job object)."""
    if name == 'base':
        return 'base'
    if name.startswith('maps_'):
        return 'maps'
    if name.startswith('metrics_'):
        return 'metrics'
    return 'cond'


def control_cache_files(d, v, splits=('train', 'dev', 'test')):
    kind = v.get('cache_kind', 'raw')
    return [f'{d}/maps/{t}_activation_{s}_{v["tag"]}_{kind}.npy' for t in splits for s in CONTROLS]


def is_control_cond(name):
    return any(f'_rfam{s}_' in name for s in CONTROLS)


def is_srfamap_cond(name):
    """An SRFAMap condition (ranks the saliency maps): neither RFAM nor occlusion."""
    return '_rfam' not in name and not name.startswith(('keep_occ_', 'retrained_occ_'))


def occlusion_files(d, splits=('train', 'dev', 'test')):
    return [f'{d}/maps/{t}_occlusion_raw.npy' for t in splits]


def build_jobs(ds, cfg):
    """All jobs of one dataset, in priority order within each split.

    Stages (dataset "stages", default ["main"] plus "controls" when the config enables
    "controls"): "main" is the base pass, RFAM ranks 1-3 and their grid and metrics;
    "controls" (2026-10-09 follow-up) adds, per variant, the RFAMs of the most negatively
    attributed and the least valuable feature (--activation-rank neg/zero), their KAR/ROAR
    grid and metrics. A dataset without "main" (liver: its main grid is archived locally)
    builds only the base job -- which must already be done from the uploaded model -- and
    the controls."""
    jobs = []
    variants = ds['variants']
    # "rfam": false (2026-10-28, IG-reference KAR study) builds no RFAM maps, grid or metrics:
    # variants[0] then only carries the CLI options of the SRFAMap jobs.
    rfam_variants = variants if ds.get('rfam', True) else []
    stages = ds.get('stages', ['main'] + (['controls'] if cfg.get('controls') else []))
    shares = cfg.get('shares', SHARES)
    for split in ds.get('splits', list(range(20))):
        d = split_dir(ds, split)
        base_done = [f'{d}/weights.pth', f'{d}/test.json'] + maps_files(d)
        if cfg.get('completeness_required', True):
            base_done.append(f'{d}/completeness.json')
        order = 0
        base = Job(ds, split, 'base', 'base', None, base_done, variant=variants[0])
        base.order = order
        jobs.append(base)
        if 'controls' in stages:
            jobs += control_jobs(ds, split, d, variants, order, shares)
        if ds.get('full_positive'):
            jobs += full_positive_jobs(ds, split, d, variants)
        if 'main' not in stages:
            continue
        for v in rfam_variants:
            order += 1
            kind = v.get('cache_kind', 'raw')
            files = [f'{d}/maps/{t}_activation_rank{r}_{v["tag"]}_{kind}.npy'
                     for t in ('train', 'dev', 'test') for r in (1, 2, 3)]
            j = Job(ds, split, 'maps', f'maps_{v["tag"]}', ['--step', 'rfam', '--activation-rank', '1'],
                    files, variant=v, after=('base',))
            j.order = order
            jobs.append(j)
        # SRFAMap arm (needs only the base pass), then each variant's RFAM arm.
        conds = []
        # Extra SRFAMap KAR-only strategies of this dataset ("sal_kar_extra", e.g. the
        # 2026-10-16 class-conditional null 'class-prior'), queued ahead of the regular arm.
        for s in ds.get('sal_kar_extra', []):
            for p in shares:
                conds.append((f'keep_{s}_p{p}', ['--roar-sign', s, '--roar-percent', str(p), '--roar-invert'],
                              variants[0], ('base',)))
        # "sal_directions" / "sal_strategies" narrow the regular SRFAMap arm (2026-10-21
        # bloodmnist_ovr: KAR only, without 'both'); the defaults are the full grid.
        for direction, prefix, invert in (('KAR', 'keep', ['--roar-invert']), ('ROAR', 'retrained', [])):
            if direction not in ds.get('sal_directions', ['KAR', 'ROAR']):
                continue
            for s in ds.get('sal_strategies', SAL_STRATEGIES):
                for p in shares:
                    conds.append((f'{prefix}_{s}_p{p}', ['--roar-sign', s, '--roar-percent', str(p)] + invert,
                                  variants[0], ('base',)))
        # "rfam_directions" narrows the RFAM arm the same way (2026-10-28 kermany_pneumonia_gl64:
        # KAR only, its ROAR answers nothing about grey levels).
        for v in rfam_variants:
            for r in (1, 2, 3):
                for direction, prefix, invert in (('KAR', 'keep', ['--roar-invert']), ('ROAR', 'retrained', [])):
                    if direction not in ds.get('rfam_directions', ['KAR', 'ROAR']):
                        continue
                    for s in RFAM_STRATEGIES:
                        for p in shares:
                            conds.append((f'{prefix}_rfam{r}_{v["tag"]}_{s}_p{p}',
                                          ['--roar-map', 'activation', '--activation-rank', str(r),
                                           '--roar-sign', s, '--roar-percent', str(p)] + invert,
                                          v, ('base', f'maps_{v["tag"]}')))
        # Occlusion arm (dataset "occlusion", 2026-10-18): one map job (train/dev/test caches,
        # --step occlusion) and the SRFAMap strategies on those maps, KAR and ROAR ("directions"
        # and "strategies" narrow them). Its score follows the entry's --attribution-mode.
        occ = ds.get('occlusion')
        if occ and split in occ.get('splits', [split]):     # "splits": occlusion on some splits only
            occ_args = ['--occlusion-patch', str(occ.get('patch', 0)), '--occlusion-stride', str(occ.get('stride', 0)),
                        '--occlusion-workers', str(occ.get('workers', 8))]
            order += 1
            j = Job(ds, split, 'maps', 'maps_occlusion', ['--step', 'occlusion'] + occ_args,
                    occlusion_files(d), variant=variants[0], after=('base',))
            j.order = order
            jobs.append(j)
            for direction, prefix, invert in (('KAR', 'keep', ['--roar-invert']), ('ROAR', 'retrained', [])):
                if direction not in occ.get('directions', ['KAR', 'ROAR']):
                    continue
                for s in occ.get('strategies', SAL_STRATEGIES):
                    for p in shares:
                        conds.append((f'{prefix}_occ_{s}_p{p}',
                                      ['--roar-map', 'occlusion', '--roar-sign', s, '--roar-percent', str(p)]
                                      + occ_args + invert, variants[0], ('base', 'maps_occlusion')))
        for name, args, v, after in conds:
            order += 1
            j = Job(ds, split, 'cond', name, ['--roar-only'] + args, [f'{d}/{name}/test.json'],
                    variant=v, cond_dir=f'{d}/{name}', after=after)
            j.order = order
            jobs.append(j)
        for v in rfam_variants if ds.get('metrics', True) else []:
            order += 1
            j = Job(ds, split, 'metrics', f'metrics_{v["tag"]}', ['--step', 'metrics'],
                    [f'{d}/faithfulness_{v["tag"]}.csv'], variant=v, after=('base', f'maps_{v["tag"]}'))
            j.order = order
            jobs.append(j)
        # "srfamap_metrics" (2026-11-06): the SRFAMap metrics of an entry without RFAM.
        if ds.get('srfamap_metrics', False):
            order += 1
            j = Job(ds, split, 'metrics', 'metrics_smm', ['--step', 'metrics', '--srfamap-metrics-only'],
                    [f'{d}/faithfulness_smm.csv'], variant=variants[0], after=('base',))
            j.order = order
            jobs.append(j)
    return select_jobs(jobs, ds, cfg)


def select_jobs(jobs, ds, cfg):
    """Narrow the generated grid to the conditions a study runs (the thesis config,
    pipeline_thesis.json, uses all of these keys):

    config "exclude_conds"       regexes; conditions whose name matches one are left out
    config "control_keep"        regex; the only control conditions (rfamneg/rfamzero) kept
    config "controls_with_main"  true: control jobs run with the main grid, not after it
    entry  "cond_keep"           regex; the only conditions of this entry
    entry  "seeded"              true: the entry reuses models copied from another tree
                                 (experiments/common/seed_model_tree.py); splits without a
                                 copied model get no jobs, so nothing is retrained there
    """
    exclude = [re.compile(x) for x in cfg.get('exclude_conds', [])]
    control_keep = re.compile(cfg['control_keep']) if cfg.get('control_keep') else None
    cond_keep = re.compile(ds['cond_keep']) if ds.get('cond_keep') else None
    out = []
    for j in jobs:
        if j.kind == 'cond':
            if any(x.search(j.name) for x in exclude):
                continue
            if control_keep and is_control_cond(j.name) and not control_keep.search(j.name):
                continue
            if cond_keep and not cond_keep.search(j.name):
                continue
        if cfg.get('controls_with_main') and j.stage == 'controls':
            j.stage = 'main'
        out.append(j)
    if ds.get('seeded'):
        missing = {j.split for j in out if not model_trained(split_dir(ds, j.split))}
        if missing:
            print(f'{ds["name"]}: no copied model in splits {sorted(missing)}: their jobs are left out', flush=True)
        out = [j for j in out if j.split not in missing]
    return out


def full_positive_jobs(ds, split, d, variants):
    """Dataset "full_positive" (2026-10-25): KAR keeping 100% of the positive pixels, so maps
    without a ranking inside the positive set (Vuong RFAM is binary) compare with SRFAMap on
    the same footing. SRFAMap conditions keep_<strategy>_p100, plus per listed "rfam_variants"
    entry a map job (it caches ranks 1-3) and keep_rfam<r>_<tag>_<strategy>_p100 for each r in
    "ranks" (default [1]; 2026-11-01: [1, 2, 3, 'neg', 'zero'] for AMM2/AMM3 and the two
    control features). A control in "ranks" adds the controls' map job maps_ctrl_<tag> (one
    pass builds 'neg' and 'zero'), which its conditions wait for. Stage 'fullpos' starts only
    after every 'main' job, metrics included. The extra variants are not in "variants", so
    they get no grid (prune_caches does cover their train/dev caches) -- and must not be in
    "variants" of the same dataset either, whose jobs would have the same keys.
    XAI metrics (2026-11-02, user: required for Vuong RFAM, share-independent): per variant
    metrics_<tag> unless "metrics" is false, and with "control_metrics" true also
    metrics_ctrl_<tag>_<neg|zero> for the controls in "ranks", as control_jobs makes them.
    "shares" (default [100]; 2026-11-03 kermany_pneumonia_gl64: the 10-90% shares too) lists
    the shares of the rfam_variants' KAR conditions, keep_rfam<r>_<tag>_<strategy>_p<share>,
    queued share by share in the listed order; the SRFAMap conditions stay at 100%.
    "roar" true (2026-11-04) adds the ROAR counterparts at the 100% share only, whatever
    "shares" lists: retrained_<strategy>_p100 and retrained_rfam<r>_<tag>_<strategy>_p100."""
    fp = ds['full_positive']
    strategies = fp.get('strategies', RFAM_STRATEGIES)
    roar = [(100, 'retrained', [])] if fp.get('roar', False) else []
    jobs, order = [], 2000
    for p, prefix, invert in [(100, 'keep', ['--roar-invert'])] + roar:
        for s in strategies:
            order += 1
            name = f'{prefix}_{s}_p{p}'
            j = Job(ds, split, 'cond', name, ['--roar-only', '--roar-sign', s, '--roar-percent', str(p)] + invert,
                    [f'{d}/{name}/test.json'], variant=variants[0], cond_dir=f'{d}/{name}', after=('base',),
                    stage='fullpos')
            j.order = order
            jobs.append(j)
    for v in fp.get('rfam_variants', []):
        kind = v.get('cache_kind', 'raw')
        order += 1
        mapsname = f'maps_{v["tag"]}'
        j = Job(ds, split, 'maps', mapsname, ['--step', 'rfam', '--activation-rank', '1'],
                [f'{d}/maps/{t}_activation_rank{r}_{v["tag"]}_{kind}.npy' for t in ('train', 'dev', 'test') for r in (1, 2, 3)],
                variant=v, after=('base',), stage='fullpos')
        j.order = order
        jobs.append(j)
        ranks = fp.get('ranks', [1])
        ctrlname = f'maps_ctrl_{v["tag"]}'
        if any(r in CONTROLS for r in ranks):
            order += 1
            j = Job(ds, split, 'maps', ctrlname, ['--step', 'rfam', '--activation-rank', 'neg'],
                    control_cache_files(d, v), variant=v, after=('base',), stage='fullpos')
            j.order = order
            jobs.append(j)
        for p, prefix, invert in [(p, 'keep', ['--roar-invert']) for p in fp.get('shares', [100])] + roar:
            for r in ranks:
                for s in strategies:
                    order += 1
                    name = f'{prefix}_rfam{r}_{v["tag"]}_{s}_p{p}'
                    j = Job(ds, split, 'cond', name,
                            ['--roar-only', '--roar-map', 'activation', '--activation-rank', str(r),
                             '--roar-sign', s, '--roar-percent', str(p)] + invert,
                            [f'{d}/{name}/test.json'], variant=v, cond_dir=f'{d}/{name}',
                            after=('base', ctrlname if r in CONTROLS else mapsname), stage='fullpos')
                    j.order = order
                    jobs.append(j)
        if fp.get('metrics', True):
            order += 1
            j = Job(ds, split, 'metrics', f'metrics_{v["tag"]}', ['--step', 'metrics'],
                    [f'{d}/faithfulness_{v["tag"]}.csv'], variant=v, after=('base', mapsname), stage='fullpos')
            j.order = order
            jobs.append(j)
        for s in [r for r in ranks if r in CONTROLS] if fp.get('control_metrics', False) else []:
            order += 1
            j = Job(ds, split, 'metrics', f'metrics_ctrl_{v["tag"]}_{s}', ['--step', 'metrics', '--activation-rank', s],
                    [f'{d}/faithfulness_{v["tag"]}_{s}.csv'], variant=v, after=('base', ctrlname), stage='fullpos')
            j.order = order
            jobs.append(j)
    return jobs


def control_jobs(ds, split, d, variants, order, shares=SHARES):
    """Per variant: one map job (--step rfam --activation-rank neg builds 'neg' and 'zero'
    for train/dev/test in one pass), 60 conditions (2 controls x KAR/ROAR x 3 strategies x
    5 shares) and one metrics job per control. Orders start after the main jobs' (<= 330).
    Dataset "control_directions" narrows the conditions (default KAR and ROAR) and
    "control_metrics": false drops the metrics jobs (2026-11-03 kermany_pneumonia_gl64: KAR
    only, neg/zero maps need no metrics)."""
    jobs = []
    order = 1000
    directions = ds.get('control_directions', ['KAR', 'ROAR'])
    for v in variants:
        tag, mapsname = v['tag'], f'maps_ctrl_{v["tag"]}'
        j = Job(ds, split, 'maps', mapsname, ['--step', 'rfam', '--activation-rank', 'neg'],
                control_cache_files(d, v), variant=v, after=('base',), stage='controls')
        j.order = order
        jobs.append(j)
        for s in CONTROLS:
            for direction, prefix, invert in (('KAR', 'keep', ['--roar-invert']), ('ROAR', 'retrained', [])):
                if direction not in directions:
                    continue
                for strat in RFAM_STRATEGIES:
                    for p in shares:
                        order += 1
                        name = f'{prefix}_rfam{s}_{tag}_{strat}_p{p}'
                        j = Job(ds, split, 'cond', name,
                                ['--roar-only', '--roar-map', 'activation', '--activation-rank', s,
                                 '--roar-sign', strat, '--roar-percent', str(p)] + invert,
                                [f'{d}/{name}/test.json'], variant=v, cond_dir=f'{d}/{name}',
                                after=('base', mapsname), stage='controls')
                        j.order = order
                        jobs.append(j)
        for s in CONTROLS if ds.get('control_metrics', True) else ():
            order += 1
            j = Job(ds, split, 'metrics', f'metrics_ctrl_{tag}_{s}', ['--step', 'metrics', '--activation-rank', s],
                    [f'{d}/faithfulness_{tag}_{s}.csv'], variant=v, after=('base', mapsname), stage='controls')
            j.order = order
            jobs.append(j)
    return jobs


def command(job, cfg, gpu, trained=None):
    """``trained`` (export only): build the base command as if the model were (not) trained,
    instead of looking at the disk."""
    ds, v = job.ds, job.variant
    d = split_dir(ds, job.split)
    cli = [expand(cfg['python']), 'statistical_radiomics_saliency_maps.py',
           '-b', str(job.split), '-e', str(job.split + 1), '-d', str(gpu),
           '-dt', expand(cfg['data']), '-dn', ds['dn'], '-r', os.path.dirname(d), '-m', 'mlp',
           '--hidden-size', '128', '--hidden-layers', '4', '--batch-size', '60', '--saliency-batch-size', '1']
    if job.kind == 'base':
        if model_trained(d) if trained is None else trained:
            # Finished model, missing/stale maps: regenerate maps only, never retrain.
            cli += ['--step', 'saliency', '--regenerate-saliency']
        else:
            cli += ['--skip-roar', '--skip-metrics']
    else:
        cli += job.args
    cli += shlex.split(cfg.get('common_args', '')) + shlex.split(ds.get('extra', '')) + shlex.split(v.get('args', ''))
    return cli


def gpu_free_mib(cfg=None):
    if cfg and cfg.get('test_gpu_free_mib'):      # tests only: no nvidia-smi
        return {int(k): v for k, v in cfg['test_gpu_free_mib'].items()}
    try:
        out = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.total,memory.used', '--format=csv,noheader,nounits'],
                             capture_output=True, text=True, timeout=20).stdout
        return {int(i): int(t) - int(u) for i, t, u in (line.split(',') for line in out.strip().splitlines())}
    except Exception:
        return {}


def disk_free_gb(path):
    return shutil.disk_usage(expand(path)).free / 1e9


def signal_job(proc, sig):
    """Signal a job's whole session (it may have spawned helpers); terminate() where
    process groups do not exist (the Windows test harness)."""
    try:
        if hasattr(os, 'killpg'):
            os.killpg(proc.pid, sig)
        else:
            proc.terminate()
    except (ProcessLookupError, OSError):
        pass


def pid_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # A zombie or a reused PID running something else is not our job.
    try:
        with open(f'/proc/{pid}/cmdline', 'rb') as f:
            return b'statistical_radiomics_saliency_maps.py' in f.read()
    except OSError:
        return False


class Scheduler:
    def __init__(self, cfg, dry_run=False):
        self.cfg, self.dry_run = cfg, dry_run
        self.log_dir = expand(cfg['log_dir'])
        os.makedirs(self.log_dir, exist_ok=True)
        self.jobs = []
        for i, ds in enumerate(cfg['datasets']):
            for j in build_jobs(ds, cfg):
                j.ds_index = i
                self.jobs.append(j)
        self.by_key = {j.key: j for j in self.jobs}
        self.running = {}           # key -> (job, Popen, gpu, start, log path)
        self.adopted = {}           # key -> (pid, gpu, mem): still running from a previous scheduler
        self.failed = {}            # key -> reason (gave up)
        self.stop = False

    # -- surviving jobs of a previous scheduler instance ------------------------------
    # A restarted scheduler must not launch a second copy of a job that is still running
    # (it would also delete that job's unfinished condition directory). running.json lists
    # every child with its PID; on start, any of them still alive is "adopted": its memory
    # is counted and its key is not launched until the PID is gone.
    def save_running(self):
        state = {k: {'pid': p.pid, 'gpu': g, 'mem': j.mem()} for k, (j, p, g, _, _) in self.running.items()}
        state.update({k: {'pid': pid, 'gpu': g, 'mem': m} for k, (pid, g, m) in self.adopted.items()})
        tmp = f'{self.log_dir}/running.json.tmp'
        with open(tmp, 'w') as f:
            json.dump(state, f)
        os.replace(tmp, f'{self.log_dir}/running.json')

    def adopt_survivors(self):
        path = f'{self.log_dir}/running.json'
        if not os.path.exists(path):
            return
        with open(path) as f:
            state = json.load(f)
        for key, s in state.items():
            if pid_alive(s['pid']) and key in self.by_key:
                self.adopted[key] = (s['pid'], s['gpu'], s['mem'])
                self.event(f'ADOPT {key} pid {s["pid"]} still running from a previous scheduler')

    def reap_adopted(self):
        for key, (pid, gpu, _) in list(self.adopted.items()):
            if not pid_alive(pid):
                del self.adopted[key]
                job = self.by_key[key]
                if job.done() and job.kind == 'cond':
                    # Same tidy-up as finish(): until 2026-10-08 conditions finished under an
                    # adopted PID kept their modified images and caches (up to ~95 MB each).
                    self.tidy_condition(job, self.log_tail(job))
                self.event(f'{"DONE " if job.done() else "LOST "} {key} (adopted pid {pid} ended)')

    def log_tail(self, job, size=20000):
        log = f'{self.log_dir}/{job.ds["name"]}/{job.split}/{job.name}.log'
        try:
            with open(log, 'rb') as f:
                f.seek(max(0, os.path.getsize(log) - size))
                return f.read().decode(errors='replace')
        except OSError:
            return ''

    def event(self, msg):
        line = f'{time.strftime("%F %T")} {msg}'
        print(line, flush=True)
        with open(f'{self.log_dir}/events.log', 'a') as f:
            f.write(line + '\n')

    def deps_done(self, job):
        for a in job.after:
            if self.by_key[f'{job.ds["name"]}/{job.split}/{a}'].done():
                continue
            # A 'fullpos' job that does not read the SRFAMap maps needs only the trained model
            # from the base pass, not the train/dev saliency maps a map rebuild is restoring.
            reads_srfamap = job.kind == 'cond' and is_srfamap_cond(job.name)
            if a == 'base' and job.stage == 'fullpos' and not reads_srfamap \
                    and model_trained(split_dir(job.ds, job.split)):
                continue
            return False
        return True

    def is_map_rebuild(self, job):
        """A base job of a trained model only regenerates maps (it never retrains)."""
        return job.kind == 'base' and model_trained(split_dir(job.ds, job.split))

    def gpus_for(self, job):
        return self.cfg['gpus']['metrics'] if job.kind == 'metrics' else self.cfg['gpus']['compute']

    def committed(self, gpu):
        return (sum(j.mem() for j, _, g, _, _ in self.running.values() if g == gpu)
                + sum(m for _, g, m in self.adopted.values() if g == gpu))

    def heavy_on(self, gpu):
        # Adopted jobs carry no kind; their memory estimate tells (conditions are < 1 GB).
        return (sum(1 for j, _, g, _, _ in self.running.values() if g == gpu and j.kind in ('maps', 'base'))
                + sum(1 for _, g, m in self.adopted.values() if g == gpu and m >= 2000))

    def count_on(self, gpu, kind=None):
        """Jobs on ``gpu`` (of ``kind`` only, if given; an adopted job's kind is read from
        its name)."""
        return (sum(1 for j, _, g, _, _ in self.running.values() if g == gpu and kind in (None, j.kind))
                + sum(1 for key, (_, g, _) in self.adopted.items()
                      if g == gpu and kind in (None, kind_of_name(key.split('/', 2)[2]))))

    def pending(self, stage, metrics=True, map_rebuilds=True):
        """True while any job of ``stage`` (with metrics=False: any base/maps/condition
        job; with map_rebuilds=False: not counting base jobs that only regenerate maps of a
        trained model) is unfinished and not given up. A base job counts for 'main' only."""
        return any((j.stage == stage) and (metrics or j.kind != 'metrics')
                   and (map_rebuilds or not self.is_map_rebuild(j))
                   and j.key not in self.failed and not j.done() for j in self.jobs)

    def candidates(self, now):
        # 'controls' starts only after every 'main' job -- metrics included -- is done.
        # With defer_metrics, a stage's metrics wait for that stage's whole KAR/ROAR grid.
        # A map rebuild (e.g. the one 'fullpos' itself triggers by unpruning SRFAMap maps)
        # does not hold the later stages: their jobs wait for it through deps_done instead.
        held = {'controls', 'fullpos'} if self.pending('main', map_rebuilds=False) else set()
        defer = {s for s in ('main', 'controls')
                 if self.cfg.get('defer_metrics', False) and self.pending(s, metrics=False)}
        for j in self.jobs:
            # not for a held stage: its maps are rebuilt when it is released, not now
            if j.kind == 'cond' and is_srfamap_cond(j.name) and not j.done() and j.stage not in held:
                self.unprune_srfamap(j)
            elif j.kind == 'cond' and j.stage == 'fullpos' and not j.done() and j.stage not in held:
                self.unprune_rfam(j)
        ready = [j for j in self.jobs
                 if j.key not in self.running and j.key not in self.adopted and j.key not in self.failed
                 and now >= j.not_before and not j.done() and self.deps_done(j)
                 and j.stage not in held
                 and not (j.stage in defer and j.kind == 'metrics')]
        ready.sort(key=lambda j: j.priority(j.ds_index))
        return self.fair_share(ready)

    def fair_share(self, ready):
        """Reorder the ready conditions, and the ready metrics jobs, so each next one comes
        from the dataset with the fewest jobs of that kind running (counting the ones placed
        ahead of it in this list). Sorted by dataset alone, the first dataset took every
        free slot and the others waited for it to finish (2026-10-06: bloodmnist and
        tuberculosis_masked had 0 conditions started while liver_masked ran 48; 2026-10-10
        the same for metrics, which all went to liver_masked). ``ready`` is sorted by kind
        first, so each kind is one contiguous block and keeps its place."""
        out = []
        for kind in sorted({j.kind for j in ready}, key=KIND_RANK.get):
            block = [j for j in ready if j.kind == kind]
            out += self._interleave(block, kind) if kind in ('cond', 'metrics') else block
        return out

    def _interleave(self, jobs, kind):
        queues = {}
        for j in jobs:                       # already in split/order order per dataset
            queues.setdefault(j.ds['name'], []).append(j)
        load = {name: 0 for name in queues}
        for j, *_ in self.running.values():
            if j.kind == kind and j.ds['name'] in load:
                load[j.ds['name']] += 1
        for key in self.adopted:
            name, _, job_name = key.split('/', 2)
            if name in load and kind_of_name(job_name) == kind:
                load[name] += 1
        # Ties (equal running counts) go to the dataset with the fewest jobs of this kind
        # finished, then config order. Config order alone starved the last dataset: a
        # finishing job drops its own dataset to the same count as the waiting one, so the
        # earlier dataset won its slot back every time (2026-10-10: raw_tuberculosis got no
        # metrics slot while liver_masked and tuberculosis_masked reclaimed theirs).
        served = {name: 0 for name in queues}
        for j in self.jobs:
            if j.kind == kind and j.ds['name'] in served and j.done():
                served[j.ds['name']] += 1
        order = {name: i for i, name in enumerate(queues)}
        # A dataset's "priority" (default 0) outranks the fair share: higher goes first
        # (2026-10-21: bloodmnist_ovr ahead of the bloodmnist occlusion conditions).
        prio = {j.ds['name']: j.ds.get('priority', 0) for j in jobs}
        heads = {name: 0 for name in queues}
        interleaved = []
        while len(interleaved) < len(jobs):
            name = min((n for n in queues if heads[n] < len(queues[n])),
                       key=lambda n: (-prio[n], load[n], served[n], order[n]))
            interleaved.append(queues[name][heads[name]])
            heads[name] += 1
            load[name] += 1
        return interleaved

    def launch(self, job, gpu):
        d = split_dir(job.ds, job.split)
        if job.cond_dir and os.path.isdir(job.cond_dir) and not os.path.exists(f'{job.cond_dir}/test.json'):
            shutil.rmtree(job.cond_dir)      # interrupted earlier run; a stale cache would be re-served
        log_dir = f'{self.log_dir}/{job.ds["name"]}/{job.split}'
        os.makedirs(log_dir, exist_ok=True)
        log = f'{log_dir}/{job.name}.log'
        cli = command(job, self.cfg, gpu)
        env = dict(os.environ, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
                   RAYON_NUM_THREADS='8', TQDM_DISABLE='1')
        with open(log, 'a') as f:
            f.write(f'\n===== {time.strftime("%F %T")} attempt {job.attempts + 1} gpu {gpu}\n{" ".join(cli)}\n')
        with open(log, 'a') as out:   # the child keeps its own copy; ours must not leak
            proc = subprocess.Popen(cli, cwd=expand(self.cfg['repo']), env=env, stdout=out,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        job.attempts += 1
        self.running[job.key] = (job, proc, gpu, time.time(), log)
        self.event(f'START {job.key} gpu{gpu} est {job.mem()} MiB (attempt {job.attempts})')

    def finish(self, key, rc):
        job, _, gpu, start, log = self.running.pop(key)
        job.timed_out = False
        took = time.time() - start
        tail = ''
        try:
            with open(log, 'rb') as f:
                f.seek(max(0, os.path.getsize(log) - 20000))
                tail = f.read().decode(errors='replace')
        except OSError:
            pass
        if job.done():
            # Includes exit-time crashes (OpenBLAS "Bad memory unallocation") after the
            # outputs were written: the outputs are what count.
            if job.kind == 'cond':
                self.tidy_condition(job, tail)
            note = '' if rc == 0 else f' (exit {rc} after writing its outputs - kept)'
            self.event(f'DONE  {key} in {took:.0f}s{note}')
            return
        if OOM_PATTERN.search(tail):
            job.not_before = time.time() + self.cfg.get('oom_backoff_s', 600)
            job.attempts -= 1        # memory pressure is not the job's fault
            self.event(f'OOM   {key} on gpu{gpu} after {took:.0f}s - requeued, back-off')
            return
        if job.attempts >= self.cfg.get('max_attempts', 3):
            self.failed[key] = f'exit {rc}'
            self.event(f'FAIL  {key} exit {rc} after {job.attempts} attempts - giving up; see {log}')
        else:
            job.not_before = time.time() + 120
            self.event(f'RETRY {key} exit {rc} after {took:.0f}s (attempt {job.attempts}); see {log}')

    # -- map cache pruning (config "prune_caches") ------------------------------------
    # Train/dev map caches are read only by the KAR/ROAR conditions; the metrics need only
    # the test caches. Once every condition of a split that reads a cache is done, its
    # train/dev arrays (about two thirds of a split's maps) are deleted and replaced by a
    # <file>.pruned marker. Nothing is lost: should such a condition ever be rerun, the
    # CLI regenerates a missing cache. Groups: SRFAMap saliency maps (read by the 40
    # SRFAMap conditions) and each RFAM variant's rank caches (its 90 conditions).
    def prune_caches(self):
        if not self.cfg.get('prune_caches', False):
            return
        if not hasattr(self, 'pruned'):
            self.pruned = set()
        by_split = {}
        for j in self.jobs:
            by_split.setdefault((j.ds['name'], j.split), []).append(j)
        for (ds_name, split), js in by_split.items():
            base = next(j for j in js if j.kind == 'base')
            d = split_dir(base.ds, split)
            groups = [('srfamap', [j for j in js if j.kind == 'cond' and is_srfamap_cond(j.name)],
                       [f'{d}/maps/{t}_saliency_raw.npy' for t in ('train', 'dev')])]
            # The "full_positive" variants too (2026-11-01): their train/dev caches, rebuilt for
            # the p100 ranks 2-3 and controls, go once every p100 condition reading them is done.
            for v in base.ds['variants'] + base.ds.get('full_positive', {}).get('rfam_variants', []):
                kind = v.get('cache_kind', 'raw')
                variant_conds = [j for j in js if j.kind == 'cond' and f'_{v["tag"]}_' in j.name]
                groups.append((v['tag'], [j for j in variant_conds if not is_control_cond(j.name)],
                               [f'{d}/maps/{t}_activation_rank{r}_{v["tag"]}_{kind}.npy'
                                for t in ('train', 'dev') for r in (1, 2, 3)]))
                groups.append((f'{v["tag"]} controls', [j for j in variant_conds if is_control_cond(j.name)],
                               control_cache_files(d, v, ('train', 'dev'))))
            groups.append(('occlusion', [j for j in js if j.kind == 'cond' and not is_srfamap_cond(j.name)
                                         and '_rfam' not in j.name], occlusion_files(d, ('train', 'dev'))))
            for tag, conds, files in groups:
                key = (ds_name, split, tag)
                if key in self.pruned or not conds:
                    continue
                if any(c.key in self.running or c.key in self.adopted or not c.done() for c in conds):
                    continue
                freed = 0
                for f in files:
                    if os.path.exists(f):
                        freed += os.path.getsize(f)
                        with open(f + '.pruned', 'w') as m:
                            m.write(f'removed {time.strftime("%F %T")} after all {len(conds)} conditions were done\n')
                        os.remove(f)
                self.pruned.add(key)
                if freed:
                    self.event(f'PRUNE {ds_name}/{split} {tag} train/dev caches: {freed / 1e9:.2f} GB freed')

    def unprune_srfamap(self, job):
        """An SRFAMap condition that has to run again (e.g. its result was removed) loads the
        train/dev saliency maps from cache and cannot rebuild them itself. If they were pruned,
        drop the markers: the base job is then not done, regenerates the maps (maps only, it
        never retrains), and the condition runs after it."""
        d = split_dir(job.ds, job.split)
        markers = [f'{d}/maps/{t}_saliency_raw.npy.pruned' for t in ('train', 'dev')]
        if any(os.path.exists(m) and not os.path.exists(m[:-len('.pruned')]) for m in markers):
            for m in markers:
                if os.path.exists(m):
                    os.remove(m)
            getattr(self, 'pruned', set()).discard((job.ds['name'], job.split, 'srfamap'))
            self.event(f'UNPRUNE {job.ds["name"]}/{job.split} srfamap: {job.name} needs the train/dev maps; '
                       f'base regenerates them first')

    def unprune_rfam(self, job):
        """A 'fullpos' RFAM condition queued after its train/dev caches were pruned (2026-11-04,
        ROAR at 100%): the map job counts a marker as done, so up to 15 parallel conditions of
        a split would each regenerate the same files. Drop the markers: the map job then runs
        once and the conditions wait for it."""
        maps = self.by_key[f'{job.ds["name"]}/{job.split}/{job.after[-1]}']
        markers = [f + '.pruned' for f in maps.done_files if not os.path.exists(f) and os.path.exists(f + '.pruned')]
        if markers:
            for m in markers:
                os.remove(m)
            tag = job.variant['tag']
            getattr(self, 'pruned', set()).discard((job.ds['name'], job.split, f'{tag} controls' if is_control_cond(job.name) else tag))
            self.event(f'UNPRUNE {job.ds["name"]}/{job.split} {tag}: {job.name} needs the train/dev caches; '
                       f'{maps.name} regenerates them first')

    def tidy_condition(self, job, tail):
        d = job.cond_dir
        if 'no epoch improved' in tail:
            with open(f'{d}/collapse.json', 'w') as f:
                json.dump({'collapsed': True, 'reason': 'no epoch improved during retraining'}, f)
        for sub in ('modified_train_dev_images', 'modified_test_images'):
            shutil.rmtree(f'{d}/{sub}', ignore_errors=True)
        for name in os.listdir(d):
            if name.endswith(('.npy', '.pt', '.pth')):
                os.remove(f'{d}/{name}')

    def write_status(self):
        # Running = started by this scheduler or adopted from a previous one (until
        # 2026-10-10 only the former were counted, so right after a live swap the file
        # showed a handful of jobs while 30+ were running).
        active = set(self.running) | set(self.adopted)
        lines = [time.strftime('%F %T'),
                 f'running {len(active)} ({len(self.adopted)} adopted), failed {len(self.failed)}', '']
        for ds in self.cfg['datasets']:
            for stage in ('main', 'controls', 'fullpos'):
                js = [j for j in self.jobs if j.ds is ds and j.stage == stage]
                if not js:
                    continue
                parts = []
                for kind in ('base', 'maps', 'cond', 'metrics'):
                    k = [j for j in js if j.kind == kind]
                    if k:
                        parts.append(f'{kind} {sum(j.done() for j in k)}/{len(k)}'
                                     f' ({sum(1 for j in k if j.key in active)} running)')
                label = ds['name'] if stage == 'main' else f'  + {stage}'
                lines.append(f'{label:22s} ' + ', '.join(parts))
        if self.failed:
            lines += ['', 'gave up:'] + [f'  {k}: {v}' for k, v in sorted(self.failed.items())]
        with open(f'{self.log_dir}/status.txt', 'w') as f:
            f.write('\n'.join(lines) + '\n')

    def plan(self):
        now = time.time()
        for ds in self.cfg['datasets']:
            js = [j for j in self.jobs if j.ds is ds]
            todo = [j for j in js if not j.done()]
            print(f'{ds["name"]}: {len(js)} jobs, {len(js) - len(todo)} done, '
                  f'{len(todo)} to do ({", ".join(f"{k} {sum(1 for j in todo if j.kind == k)}" for k in KIND_RANK)})')
        ready = self.candidates(now)
        print(f'\nready now: {len(ready)}; first 15 in priority order:')
        for j in ready[:15]:
            print(f'  {j.key:55s} {j.kind:7s} est {j.mem()} MiB')
        if ready:
            print('\nexample command:', ' '.join(command(ready[0], self.cfg, self.gpus_for(ready[0])[0])))

    def run(self):
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, 'stop', True))
        signal.signal(signal.SIGINT, lambda *_: setattr(self, 'stop', True))
        budget = self.cfg.get('budget_mib', 14500)
        max_per_gpu = self.cfg.get('max_jobs_per_gpu', 14)
        # Optional per-kind cap on each GPU, e.g. {"cond": 7, "metrics": 1}: conditions
        # outrank metrics, so without a cond cap they would take every slot. The caps hold
        # only while jobs of another kind are waiting too; a kind left on its own uses the
        # GPUs as before (so metrics after the grid are not held at one per GPU).
        kind_caps = self.cfg.get('max_per_gpu_by_kind', {})
        max_total = self.cfg.get('max_total_jobs', 40)
        margin = self.cfg.get('free_margin_mib', 800)
        max_heavy = self.cfg.get('max_heavy_per_gpu', 2)
        limits = {'base': 4 * 3600, 'maps': 5400, 'cond': 3600, 'metrics': 5 * 3600}
        limits.update(self.cfg.get('max_runtime_s', {}))
        self.event(f'scheduler start: {len(self.jobs)} jobs, {sum(j.done() for j in self.jobs)} already done')
        self.adopt_survivors()
        while not self.stop:
            for key, (job, proc, *_rest) in list(self.running.items()):
                rc = proc.poll()
                if rc is not None:
                    self.finish(key, rc)
            self.reap_adopted()
            self.prune_caches()
            now = time.time()
            # A job past its kind's time limit is hung (kermany split 1's dev maps spun at
            # 100% CPU for 5 h on one image): end it; finish() then retries or gives up.
            for key, (job, proc, gpu, start, log) in list(self.running.items()):
                limit = limits.get(job.name, limits[job.kind])     # a job name (maps_occlusion) may override its kind
                if now - start > limit and not getattr(job, 'timed_out', False):
                    job.timed_out = True
                    self.event(f'TIMEOUT {key} after {now - start:.0f}s (limit {limit}s) - terminating')
                    signal_job(proc, signal.SIGTERM)
            pending = [j for j in self.jobs if j.key not in self.failed and not j.done()]
            if not pending and not self.running and not self.adopted:
                self.event('all jobs done')
                break
            free_disk = disk_free_gb(self.cfg['data'])
            if free_disk < self.cfg.get('min_free_disk_gb', 10):
                if not getattr(self, 'disk_paused', False):
                    self.event(f'disk has {free_disk:.1f} GB free - not starting new jobs until it recovers')
                self.disk_paused = True
            else:
                if getattr(self, 'disk_paused', False):
                    self.event(f'disk has {free_disk:.1f} GB free again - resuming')
                self.disk_paused = False
                free = gpu_free_mib(self.cfg)
                launched_mem = {}
                n_compute = sum(1 for j, *_ in self.running.values() if j.kind != 'metrics')
                # Reservation: when a job does not fit anywhere, the GPU closest to fitting
                # it is reserved -- no lower-priority job starts there until it does.
                # Otherwise every 0.6 GB a finishing condition frees goes to the next
                # condition and a 2.5-4 GB map build or base pass waits forever.
                reserved = set()
                ready = self.candidates(now)
                ready_kinds = {j.kind for j in ready}
                max_kind_per_gpu = {k: v for k, v in kind_caps.items() if ready_kinds - {k}}
                for job in ready:
                    # The total cap limits CPU load from compute jobs; metrics have their own
                    # GPU(s), bounded by its memory budget and max_jobs_per_gpu.
                    if job.kind != 'metrics' and n_compute >= max_total:
                        continue
                    need = job.mem()
                    heavy = job.kind in ('maps', 'base')
                    placed = False
                    for gpu in self.gpus_for(job):
                        if gpu in reserved or (heavy and self.heavy_on(gpu) >= max_heavy):
                            continue
                        if job.kind in max_kind_per_gpu and self.count_on(gpu, job.kind) >= max_kind_per_gpu[job.kind]:
                            continue
                        fits_budget = self.committed(gpu) + need <= budget
                        # Memory just promised to jobs launched this cycle is not visible
                        # to nvidia-smi yet.
                        fits_device = free.get(gpu, 0) - launched_mem.get(gpu, 0) >= need + margin
                        if fits_budget and fits_device and self.count_on(gpu) < max_per_gpu:
                            self.launch(job, gpu)
                            launched_mem[gpu] = launched_mem.get(gpu, 0) + need
                            if job.kind != 'metrics':
                                n_compute += 1
                            placed = True
                            break
                    if not placed and heavy:
                        # Only a GPU that may take another heavy job is worth holding for it,
                        # and only one whose per-kind cap would still let this job start there:
                        # holding a GPU the job can never use idles it for every other job.
                        pool = [g for g in self.gpus_for(job)
                                if g not in reserved and self.heavy_on(g) < max_heavy
                                and not (job.kind in max_kind_per_gpu
                                         and self.count_on(g, job.kind) >= max_kind_per_gpu[job.kind])]
                        if pool:
                            reserved.add(min(pool, key=lambda g: (self.count_on(g) >= max_per_gpu,
                                                                  self.committed(g) + launched_mem.get(g, 0))))
            self.save_running()
            self.write_status()
            time.sleep(self.cfg.get('poll_s', 15))
        if self.stop:
            # A deliberate stop ends this scheduler's own jobs, so nothing keeps writing
            # unsupervised; a restart redoes them (finished outputs are kept).
            for key, (job, proc, *_rest) in list(self.running.items()):
                signal_job(proc, signal.SIGTERM)
            for key, (job, proc, *_rest) in list(self.running.items()):
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    signal_job(proc, signal.SIGKILL)
                self.running.pop(key)
                self.event(f'STOP  {key} terminated')
            self.save_running()
        self.write_status()


JOB_ENV = {'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4',
           'RAYON_NUM_THREADS': '8', 'TQDM_DISABLE': '1'}
MODEL_FILES = ('weights.pth', 'test.json', 'features_cache.pt', 'test_features_cache.pt')


def export_jobs(s, path):
    """--export-jobs: every job of the config as JSON, for running them with another queue:
    with the command (GPU as the placeholder "{gpu}"), its done files and dependencies.
    Read-only like --dry-run, and unlike it never calls candidates(), which can unprune."""
    cfg = s.cfg
    limits = {'base': 4 * 3600, 'maps': 5400, 'cond': 3600, 'metrics': 5 * 3600}
    limits.update(cfg.get('max_runtime_s', {}))
    ordered = sorted(s.jobs, key=lambda j: j.priority(j.ds_index))
    out = []
    for seq, j in enumerate(ordered):
        d = split_dir(j.ds, j.split)
        deps = []
        for a in j.after:
            # Same exception as deps_done(): a fullpos job that does not read SRFAMap maps
            # needs only the trained model, not the base job's maps.
            alt = (a == 'base' and j.stage == 'fullpos'
                   and not (j.kind == 'cond' and is_srfamap_cond(j.name)))
            deps.append({'key': f'{j.ds["name"]}/{j.split}/{a}',
                         'or_files': [f'{d}/{f}' for f in MODEL_FILES] if alt else []})
        entry = {
            'key': j.key, 'tree': j.ds['name'], 'split': j.split, 'name': j.name, 'kind': j.kind,
            'stage': j.stage, 'kind_rank': KIND_RANK[j.kind], 'ds_index': j.ds_index, 'order': j.order,
            'seq': seq, 'tree_priority': j.ds.get('priority', 0),
            'argv': command(j, cfg, '{gpu}'), 'cwd': expand(cfg['repo']), 'env': JOB_ENV,
            'done_files': list(j.done_files), 'done': j.done(), 'deps': deps,
            'mem_mib': j.mem(), 'gpus': list(s.gpus_for(j)),
            'max_runtime_s': limits.get(j.name, limits[j.kind]),
            'cond_dir': j.cond_dir, 'log': f'{s.log_dir}/{j.ds["name"]}/{j.split}/{j.name}.log',
        }
        if j.kind == 'base':
            # The base command depends on the disk at launch: maps-only once the model exists.
            entry['argv_trained'] = command(j, cfg, '{gpu}', trained=True)
            entry['argv'] = command(j, cfg, '{gpu}', trained=False)
            entry['trained_files'] = [f'{d}/{f}' for f in MODEL_FILES]
            entry['trained'] = model_trained(d)
        out.append(entry)
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump({'created': time.strftime('%F %T'), 'jobs': out}, f)
    os.replace(tmp, path)
    print(f'exported {len(out)} jobs ({sum(e["done"] for e in out)} done) to {path}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--config', required=True)
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--export-jobs', metavar='PATH', help='write every job as JSON and exit (runs nothing)')
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = json.load(f)
    s = Scheduler(cfg, dry_run=True if args.export_jobs else args.dry_run)
    if args.export_jobs:
        export_jobs(s, args.export_jobs)
        return
    if args.dry_run:
        s.plan()
        return
    import fcntl
    lock = open(f'{s.log_dir}/scheduler.lock', 'w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit(f'another scheduler is already running on {s.log_dir}')
    s.run()


if __name__ == '__main__':
    main()
