"""Collect the robustness-check KAR results into JSON (per-split test MCC; absent cells are null).

    python -m experiments.common.collect kermany  > $SRFAMAP_RESULTS/robustness_checks/kermany256_kar.json
    python -m experiments.common.collect refdraw  > $SRFAMAP_RESULTS/robustness_checks/refdraw_kar_p10.json
"""
import json
import sys

from experiments.paths import RESULTS


def mcc(path):
    try:
        return json.load(open(path))['mcc']
    except (OSError, KeyError, ValueError):
        return None


def kermany():
    tree = f'{RESULTS}/kermany_pneumonia_logit'
    conds = ['keep_postop_p10', 'keep_rfam1_rs_bw1_r3_postop_p10', 'keep_postop_p100', 'keep_rfam1_vuong_p7_postop_p100']
    rows = {s: {'base': mcc(f'{tree}/{s}/test.json'), **{c: mcc(f'{tree}/{s}/{c}/test.json') for c in conds}}
            for s in range(20)}
    return {'tree': tree, 'grey_levels': 256, 'protocol': 'cv5', 'metric': 'test MCC', 'per_split': rows,
            'n': {k: sum(r[k] is not None for r in rows.values()) for k in ['base'] + conds}}


def refdraw():
    reported = f'{RESULTS}/liver_masked_logit'
    rows = {}
    for s in range(20):
        r = {'base': mcc(f'{reported}/{s}/test.json'), 'seed0_reported': mcc(f'{reported}/{s}/keep_postop_p10/test.json')}
        for k in (1, 2, 3):
            r[f'seed{k}'] = mcc(f'{RESULTS}/robustness_checks/refdraw/seed{k}/liver_masked_logit/{s}/keep_postop_p10/test.json')
        rows[s] = r
    keys = ['base', 'seed0_reported', 'seed1', 'seed2', 'seed3']
    return {'tree': 'liver_masked_logit', 'condition': 'keep_postop_p10 (SRFAMap positive-top, KAR 10%)',
            'metric': 'test MCC', 'per_split': rows, 'n': {k: sum(r[k] is not None for r in rows.values()) for k in keys}}


if __name__ == '__main__':
    print(json.dumps({'kermany': kermany, 'refdraw': refdraw}[sys.argv[1]](), indent=1))
