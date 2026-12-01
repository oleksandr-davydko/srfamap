"""Isolated-feature SRFAMap on a single-GPU machine, one split (2026-11-11).

The split's base model (223 features, never retrained) is copied into a tree of its own, its
SRFAMap maps are rebuilt with --isolate-feature rank1 (IG through each image's own RFAM rank-1
feature only, the other features held at the image's own values), and SRFAMap KAR 10% runs with the three
strategies (top = postop, random = random-control, bottom = least-attributed). KAR retrains
the normal 223-feature MLP. The tree is named like the reported tree ("tree" key), so every
training is seeded exactly as that tree's own KAR condition and only the map differs.
Commands come from experiments/common/pipeline.py's build_jobs/command, as on the GPU server. Progress bars are
on and the job logs unbuffered, so logs/<split>/<job>.log shows live progress.

    python -m experiments.exp7_single_feature.run_isolate_feature_local [gpu]
"""
import json, os, shutil, subprocess, sys, time
from experiments.paths import DATA, PYTHON, REPO, RESULTS
from experiments.common import pipeline as P

GPU = int(sys.argv[1]) if len(sys.argv) > 1 else 0
SPLIT = 0
ROOT = f'{RESULTS}/single_feature_results'
TREE = 'liver_masked_logit'
BASE = f'{ROOT}/base/results_{TREE}/{TREE}/{SPLIT}'
ISOLATE = 'rank1'
OUT = f'{ROOT}/results_{TREE}_iso_{ISOLATE}'
MODEL_FILES = ('weights.pth', 'test.json', 'validation.json', 'seed.json', 'feature_version.json',
               'features_cache.pt', 'test_features_cache.pt', 'mean_cache.pt', 'std_cache.pt')
CONDITIONS = ('keep_postop_p10', 'keep_random-control_p10', 'keep_least-attributed_p10')
# Pre-cv5 protocol of the base tree (one train/dev split; --train-folds 0 is in the entry's extra).
cfg = {'python': PYTHON, 'repo': REPO, 'data': DATA, 'completeness_required': True,
       'common_args': '--completeness-sample 64 --warmup-epochs 110 --dropout 0.5 --snapshot-epoch 40 --train-attempt 2'}
# the base tree was trained on one train/dev split (no folds.json): its retrains need --train-folds 0
ds = {'name': f'{TREE}_iso_{ISOLATE}', 'tree': TREE, 'dn': 'liver_fatty_masked', 'out': OUT,
      'extra': f'--resample-heldout --attribution-mode logit --train-folds 0 --isolate-feature {ISOLATE}',
      'splits': [SPLIT], 'stages': ['main'], 'rfam': False, 'metrics': False,
      'sal_directions': ['KAR'], 'sal_strategies': ['postop', 'random-control', 'least-attributed'],
      'variants': [{'tag': 'rs_bw1_r3', 'args': '--activation-bin-width 1'}]}
jobs = {j.name: j for j in P.build_jobs(ds, cfg)}
d = P.split_dir(ds, SPLIT)
log_dir = f'{OUT}/logs/{SPLIT}'
os.makedirs(log_dir, exist_ok=True)
env = {k: v for k, v in os.environ.items() if k != 'TQDM_DISABLE'}
env['PYTHONUNBUFFERED'] = '1'


def run(name):
    job = jobs[name]
    if job.done():
        print(time.strftime('%F %T'), name, 'already done', flush=True)
        return
    cli = P.command(job, cfg, GPU)
    print(time.strftime('%F %T'), 'START', name, flush=True)
    with open(f'{log_dir}/{name}.log', 'a') as log:
        log.write(f'\n===== {time.strftime("%F %T")}\n{" ".join(cli)}\n')
        log.flush()
        rc = subprocess.call(cli, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
    print(time.strftime('%F %T'), 'END', name, 'rc', rc, 'done', job.done(), flush=True)
    if rc or not job.done():
        sys.exit(f'{name} failed (log {log_dir}/{name}.log)')


os.makedirs(d, exist_ok=True)
for f in MODEL_FILES:
    if not os.path.exists(f'{d}/{f}'):
        shutil.copy2(f'{BASE}/{f}', d)
assert P.model_trained(d), 'base model files missing: the base job would retrain'
run('base')                                   # maps only (--step saliency --regenerate-saliency)
meta = json.load(open(f'{d}/maps/test_saliency_raw_meta.json'))
assert meta.get('isolate_feature') == ISOLATE, f'maps not isolated ({ISOLATE}): {meta}'
for name in CONDITIONS:
    run(name)
print(time.strftime('%F %T'), 'ALL_DONE', flush=True)
