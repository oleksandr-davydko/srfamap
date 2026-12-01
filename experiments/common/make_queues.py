"""Write the robustness-check job chains (one line = one split's chain, run sequentially, {gpu} filled in by runner.sh).

  K: Kermany at 256 grey levels, in $SRFAMAP_RESULTS/kermany_pneumonia_logit (cv5 base models and SRFAMap
     maps already there): sliding rank-1 maps, Vuong rank-1 maps, then KAR keep_rfam1_rs_bw1_r3_postop_p10,
     keep_postop_p100, keep_rfam1_vuong_p7_postop_p100. Same flags as kermany_pneumonia_gl64_cv5's jobs
     minus --grey-levels 64.
  A: liver_masked_logit with IG reference draws 1-3: copy the base model files into
     $SRFAMAP_RESULTS/robustness_checks/refdraw/seed<k>/liver_masked_logit/<split> (the tree keeps its name so the
     retrain seed_key, '<tree>/<split>/<cond>', equals the reported one), build SRFAMap maps with
     experiments/exp5_reference_draws/refdraw_cli.py, then KAR keep_postop_p10.

    python -m experiments.common.make_queues --kermany-splits 0 --out k_pilot.txt
    python -m experiments.common.make_queues --kermany-splits 1-19 --out k_rest.txt
    python -m experiments.common.make_queues --refdraw-seeds 1,2,3 --refdraw-splits 0-9 --out a.txt
"""
import argparse
import os

from experiments.paths import DATA, REPO, RESULTS
from experiments.paths import PYTHON as PY

CODE = REPO
WORK = os.path.join(RESULTS, 'robustness_checks')
LOGS = os.path.join(WORK, 'logs')
COMMON = ('-m mlp --hidden-size 128 --hidden-layers 4 --batch-size 60 --saliency-batch-size 1 '
          '--completeness-sample 64 --dropout 0.5 --train-attempt 2 --resample-heldout --attribution-mode logit '
          '--ig-baseline stratified --share-attributions --eg-baseline-chunk 1')
RS = '--activation-bin-width 1 --rfam-store'
VUONG = '--activation-method vuong'
BASE_FILES = ('weights.pth features_cache.pt test_features_cache.pt mean_cache.pt std_cache.pt '
              'seed.json folds.json test.json validation.json feature_version.json')


def splits(spec):
    out = []
    for part in spec.split(','):
        a, _, b = part.partition('-')
        out += list(range(int(a), int(b or a) + 1))
    return out


def cli(split, dn, tree, args, wrapper=''):
    return f'{PY} {wrapper}statistical_radiomics_saliency_maps.py -b {split} -e {split + 1} -d {{gpu}} -dt {DATA} -dn {dn} -r {tree} {COMMON} {args}'


def step(name, cmd, cond_dir=None):
    # cd into the repository (the CLI is run from there, as the pipeline does); log per step.
    # A KAR step is followed by the pipeline's tidy (user-approved 2026-11-29): image dumps and npy/pt removed.
    s = f'cd {CODE} && {cmd} > {LOGS}/{name}.log 2>&1'
    if cond_dir:
        s += f' && bash {REPO}/experiments/common/tidy.sh {cond_dir} {LOGS}/{name}.log'
    return s


def kermany_chain(s):
    tree = f'{RESULTS}/kermany_pneumonia_logit'
    dn = 'kermany_pneumonia'
    steps = [
        step(f'K{s}_maps_rs', cli(s, dn, tree, f'--step rfam --activation-rank 1 {RS}')),
        step(f'K{s}_maps_vuong', cli(s, dn, tree, f'--step rfam --activation-rank 1 {VUONG}')),
        step(f'K{s}_keep_rfam1_rs_bw1_r3_postop_p10', cli(s, dn, tree,
             f'--roar-only --roar-map activation --activation-rank 1 --roar-sign postop --roar-percent 10 --roar-invert {RS}'),
             f'{tree}/{s}/keep_rfam1_rs_bw1_r3_postop_p10'),
        step(f'K{s}_keep_postop_p100', cli(s, dn, tree, f'--roar-only --roar-sign postop --roar-percent 100 --roar-invert {RS}'),
             f'{tree}/{s}/keep_postop_p100'),
        step(f'K{s}_keep_rfam1_vuong_p7_postop_p100', cli(s, dn, tree,
             f'--roar-only --roar-map activation --activation-rank 1 --roar-sign postop --roar-percent 100 --roar-invert {VUONG}'),
             f'{tree}/{s}/keep_rfam1_vuong_p7_postop_p100'),
    ]
    return ' && '.join(steps)


def refdraw_chain(seed, s):
    src = f'{RESULTS}/liver_masked_logit/{s}'
    tree = f'{WORK}/refdraw/seed{seed}/liver_masked_logit'
    dn = 'liver_fatty_masked'
    copy = f'mkdir -p {tree}/{s} && cd {src} && cp -n {BASE_FILES} {tree}/{s}/'
    wrapper = f'-m experiments.exp5_reference_draws.refdraw_cli {seed} '
    maps = step(f'A{seed}_{s}_maps', cli(s, dn, tree, '--step saliency', wrapper=wrapper).replace(
        'statistical_radiomics_saliency_maps.py ', '', 1))
    kar = step(f'A{seed}_{s}_keep_postop_p10', cli(s, dn, tree, '--roar-only --roar-sign postop --roar-percent 10 --roar-invert'),
               f'{tree}/{s}/keep_postop_p10')
    return ' && '.join([copy, maps, kar])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--kermany-splits', default='')
    p.add_argument('--refdraw-seeds', default='')
    p.add_argument('--refdraw-splits', default='')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    lines = [kermany_chain(s) for s in (splits(a.kermany_splits) if a.kermany_splits else [])]
    if a.refdraw_seeds:
        # split-major so the first splits of every seed finish first
        lines += [refdraw_chain(k, s) for s in splits(a.refdraw_splits) for k in splits(a.refdraw_seeds)]
    open(a.out, 'w').write('\n'.join(lines) + '\n')
    print(f'{len(lines)} chains -> {a.out}')


if __name__ == '__main__':
    main()
