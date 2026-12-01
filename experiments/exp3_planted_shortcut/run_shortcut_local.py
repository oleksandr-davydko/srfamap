"""Shortcut sanity test on a single-GPU machine, one split, for a
shortcut dataset (default: glyph outside the liver). Base pass, gate (base test MCC must reach 1), then SRFAMap
postop 10% KAR and ROAR one after the other, then the glyph attribution and counterfactual
reports. Commands come from experiments/common/pipeline.py's build_jobs/command, as on the GPU server.

With a reference (stratified or noise, see shortcut_reference_maps.py) the model of the plain run
is copied to a tree of its own, its maps are rebuilt under that IG reference, and KAR, ROAR and
the glyph attribution report follow. The base model is not retrained; the counterfactual is
skipped, as it only reads the model.

With cv5 the model is trained from scratch under the cv5 protocol of the cv5 result trees
(2026-11-07/14): five patient folds, lowest dev loss, no warm-up or epoch-40 snapshot
(--train-folds 5 is the default), stratified shared IG references (one train image per class,
--ig-baseline stratified --share-attributions), into results_<entry>_cv5.

    python -m experiments.exp3_planted_shortcut.run_shortcut_local [plain|stratified|noise|cv5] [split] [entry]
"""
import json, os, shutil, subprocess, sys, time
from experiments.paths import DATA, PYTHON, REPO, RESULTS
from experiments.common import pipeline as P

ENTRY = sys.argv[3] if len(sys.argv) > 3 else 'liver_masked_shortcut16fatty1out'
REFERENCE = sys.argv[1] if len(sys.argv) > 1 else 'plain'
SPLIT = int(sys.argv[2]) if len(sys.argv) > 2 else 0
if REFERENCE not in ('plain', 'stratified', 'noise', 'cv5'):
    sys.exit(__doc__)
CV5 = REFERENCE == 'cv5'
REFERENCE = None if REFERENCE in ('plain', 'cv5') else REFERENCE
PLAIN = f'{RESULTS}/shortcut_results/results_{ENTRY}'
OUT = f'{PLAIN}_ref_{REFERENCE}' if REFERENCE else f'{PLAIN}_cv5' if CV5 else PLAIN
MODEL_FILES = ('weights.pth', 'test.json', 'validation.json', 'seed.json', 'feature_version.json',
               'features_cache.pt', 'test_features_cache.pt', 'mean_cache.pt', 'std_cache.pt')
# Pre-cv5 protocol (plain/stratified/noise): one train/dev split, 110-epoch warm-up, the epoch-40
# snapshot kept as a candidate. cv5 replaces common_args below.
cfg = {'python': PYTHON, 'repo': REPO, 'data': DATA, 'completeness_required': True,
       'common_args': '--completeness-sample 64 --warmup-epochs 110 --dropout 0.5 --snapshot-epoch 40 '
                      '--train-attempt 2 --train-folds 0'}
ds = {'name': ENTRY, 'dn': 'liver_fatty_' + ENTRY.removeprefix('liver_'), 'out': OUT,
      'extra': '--resample-heldout --attribution-mode logit', 'splits': [SPLIT], 'stages': ['main'],
      'rfam': False, 'metrics': False, 'sal_strategies': ['postop'],
      'variants': [{'tag': 'rs_bw1_r3', 'args': '--activation-bin-width 1'}]}
if CV5:   # common_args and dataset extras of the thesis trees (pipeline_thesis.json)
    cfg.update(common_args='--completeness-sample 64 --dropout 0.5 --train-attempt 2',
               completeness_required=False)
    ds['extra'] = ('--resample-heldout --attribution-mode logit --ig-baseline stratified '
                   '--share-attributions --eg-baseline-chunk 1')
jobs = {j.name: j for j in P.build_jobs(ds, cfg)}
log_dir = f'{OUT}/logs/{SPLIT}'
os.makedirs(log_dir, exist_ok=True)
env = dict(os.environ, TQDM_DISABLE='1', SHORTCUT_RESULTS=f'{OUT}/{ENTRY}/{SPLIT}', SHORTCUT_DATA=DATA,
           SHORTCUT_SPLIT=str(SPLIT))


def run(name):
    job = jobs[name]
    if job.done():
        print(time.strftime('%F %T'), name, 'already done', flush=True)
        return
    cli = P.command(job, cfg, 0)
    if REFERENCE and name == 'base':
        cli = [PYTHON, '-m', 'experiments.exp3_planted_shortcut.shortcut_reference_maps', '--reference', REFERENCE, '--'] + cli[2:]
    print(time.strftime('%F %T'), 'START', name, flush=True)
    with open(f'{log_dir}/{name}.log', 'a') as log:
        log.write(f'\n===== {time.strftime("%F %T")}\n{" ".join(cli)}\n')
        log.flush()
        rc = subprocess.call(cli, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
    print(time.strftime('%F %T'), 'END', name, 'rc', rc, 'done', job.done(), flush=True)
    if rc or not job.done():
        sys.exit(f'{name} failed')


def report(script, *args):
    with open(f'{OUT}/{script}_{SPLIT}.out', 'w') as out:
        subprocess.check_call([PYTHON, '-m', f'experiments.exp3_planted_shortcut.{script}', *args], cwd=REPO, env=env,
                              stdout=out, stderr=subprocess.STDOUT)


if REFERENCE:
    os.makedirs(P.split_dir(ds, SPLIT), exist_ok=True)
    for model_file in MODEL_FILES:
        shutil.copy2(f'{PLAIN}/{ENTRY}/{SPLIT}/{model_file}', P.split_dir(ds, SPLIT))
run('base')
mcc = json.load(open(f'{P.split_dir(ds, SPLIT)}/test.json'))['mcc']
print(time.strftime('%F %T'), f'GATE base test MCC {mcc:.3f}', flush=True)
if mcc < 1.0:                      # user, 2026-11-01: the model must solve the task through the glyph
    if os.environ.get('SHORTCUT_IGNORE_GATE') != '1':
        sys.exit('shortcut not learnable - KAR/ROAR not started')
    # user, 2026-11-15: "Run kar and roar on failed splits" (glyph study splits 7/9; reported apart)
    print(time.strftime('%F %T'), 'GATE ignored (SHORTCUT_IGNORE_GATE=1)', flush=True)
run('keep_postop_p10')
run('retrained_postop_p10')
report('shortcut_glyph_attribution', ENTRY)
if not REFERENCE:
    report('shortcut_counterfactual', ENTRY)
print(time.strftime('%F %T'), 'ALL_DONE', flush=True)
