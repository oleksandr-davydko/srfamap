"""Run experiments/diagnostics/ig_reference_study.py (weakness 4) or, with --study steps, ig_steps_study.py
(32 vs 128 IG steps, 2026-10-31) on one split of each listed pipeline entry.

For every entry the split's trained model (weights, feature caches, stamps) is copied into
a scratch tree, so the study never writes into a result tree, and the study runs with the
exact CLI arguments the scheduler gives that entry's map jobs (pipeline.command), i.e. the
same dataset options, attribution target and IG settings as the reported maps. Entries run
one after another on one GPU.

    python -m experiments.diagnostics.run_ig_reference_study --config experiments/common/pipeline_thesis.json \\
        --scratch $SRFAMAP_RESULTS/ig_reference_study [--entries a,b] [--split 0] [--gpu 3] [--references 0,...,7]
    python -m experiments.diagnostics.run_ig_reference_study --study steps --steps 32,128 --config ... \\
        --scratch $SRFAMAP_RESULTS/ig_steps_study
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

from experiments.paths import REPO

MODEL_FILES = ('weights.pth', 'test.json', 'validation.json', 'seed.json', 'feature_version.json',
               'features_cache.pt', 'test_features_cache.pt', 'mean_cache.pt', 'std_cache.pt')
DEFAULT_ENTRIES = ('bloodmnist_logit', 'kermany_pneumonia_logit', 'tuberculosis_masked_logit',
                   'raw_tuberculosis_logit', 'liver_masked_logit', 'liver_logit')


def load_pipeline():
    from experiments.common import pipeline
    return pipeline


def study_command(pipeline, cfg, ds, split, gpu, scratch, references, max_images, study='reference',
                  steps='32,128'):
    """The study command for one entry and split, and the (source, scratch) split dirs."""
    src = pipeline.split_dir(ds, split)
    scratch_ds = dict(ds, out=os.path.join(scratch, 'trees'))
    dst = pipeline.split_dir(scratch_ds, split)
    job = pipeline.Job(scratch_ds, split, 'base', 'base', None, [], variant=ds['variants'][0])
    cli = pipeline.command(job, cfg, gpu)
    # command() gives [python, CLI script, args...]; a trained model makes it a maps-only
    # --step saliency run -- if the copy is incomplete it would retrain, so refuse that.
    if '--step' not in cli or cli[cli.index('--step') + 1] != 'saliency':
        raise RuntimeError(f'{dst}: not a maps-only run (model files missing?): {cli}')
    out = os.path.join(scratch, 'results', ds['name'], str(split))
    if study == 'steps':
        head = [cli[0], '-m', 'experiments.diagnostics.ig_steps_study', '--out', out, '--steps', steps]
    else:
        head = [cli[0], '-m', 'experiments.diagnostics.ig_reference_study', '--out', out, '--references', references]
    head += (['--max-images', str(max_images)] if max_images else []) + ['--']
    return head + cli[2:], src, dst


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--config', required=True)
    parser.add_argument('--scratch', required=True)
    parser.add_argument('--entries', default=','.join(DEFAULT_ENTRIES))
    parser.add_argument('--split', type=int, default=0)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--references', default='0,1,2,3,4,5,6,7')
    parser.add_argument('--max-images', type=int, default=0)
    parser.add_argument('--study', choices=('reference', 'steps'), default='reference')
    parser.add_argument('--steps', default='32,128', help='--study steps: IG step counts to compare')
    args = parser.parse_args()
    pipeline = load_pipeline()
    cfg = json.load(open(args.config))
    by_name = {d['name']: d for d in cfg['datasets']}
    scratch = os.path.expanduser(args.scratch)
    for name in args.entries.split(','):
        ds = by_name[name]
        # copy the model first: command() decides maps-only vs training from the files
        src = pipeline.split_dir(ds, args.split)
        dst = pipeline.split_dir(dict(ds, out=os.path.join(scratch, 'trees')), args.split)
        os.makedirs(os.path.join(dst, 'maps'), exist_ok=True)
        for f in MODEL_FILES:
            shutil.copy2(os.path.join(src, f), os.path.join(dst, f))
        cmd, _, _ = study_command(pipeline, cfg, ds, args.split, args.gpu, scratch, args.references,
                                  args.max_images, args.study, args.steps)
        log = os.path.join(scratch, f'{name}_{args.split}.log')
        print(f'{name} split {args.split}: {" ".join(cmd)}\n  log {log}', flush=True)
        with open(log, 'w') as fh:
            rc = subprocess.call(cmd, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT)
        print(f'  exit {rc}', flush=True)


if __name__ == '__main__':
    sys.exit(main())
