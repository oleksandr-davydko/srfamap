"""Random-weight SRFAMap KAR 10% (postop) against the trained-model SRFAMap and the random-control
baseline (read-only): test MCC per tree (mean ± SD (median), n) and paired differences over splits.
Reads the base trees and the random_weights trees of pipeline_thesis.json.

    python -m experiments.exp4_model_randomisation.random_weights_kar [root]   (default $SRFAMAP_RESULTS)
"""
import json
import os
import statistics as st
import sys

from experiments.paths import RESULTS

B = sys.argv[1] if len(sys.argv) > 1 else RESULTS
RD = os.path.join(B, 'random_weights')
TREES = ['liver_logit', 'liver_masked_logit', 'raw_tuberculosis_logit', 'tuberculosis_masked_logit',
         'kermany_pneumonia_gl64', 'bloodmnist_pool_gl64']


def get(p, key='mcc'):
    if not os.path.exists(p):
        return None
    return json.load(open(p)).get(key)


def fmt(v):
    if not v:
        return 'n=0'
    sd = st.stdev(v) if len(v) > 1 else 0
    return f'{st.mean(v):.3f} ± {sd:.3f} ({st.median(v):.3f}), n={len(v)}'


def paired(a, b):
    d = [a[s] - b[s] for s in a if a[s] is not None and b.get(s) is not None]
    if not d:
        return '-'
    return f'{st.mean(d):+.3f}, n={len(d)}, {sum(x > 0 for x in d)}/{len(d)} higher'


print('| tree | base model | random net (no removal) | SRFAMap trained | SRFAMap random weights | random-control | random weights − trained | random weights − random-control |')
print('|---|---|---|---|---|---|---|---|')
for t in TREES:
    S = range(20)
    base = {s: get(f'{B}/{t}/{s}/test.json') for s in S}
    rnet = {s: get(f'{RD}/{t}/{s}/random_weights.json', 'random_test_mcc') for s in S}
    tr = {s: get(f'{B}/{t}/{s}/keep_postop_p10/test.json') for s in S}
    rw = {s: get(f'{RD}/{t}/{s}/keep_postop_p10/test.json') for s in S}
    rc = {s: get(f'{B}/{t}/{s}/keep_random-control_p10/test.json') for s in S}
    vals = lambda d: [x for x in d.values() if x is not None]
    print(f'| {t} | {fmt(vals(base))} | {fmt(vals(rnet))} | {fmt(vals(tr))} | {fmt(vals(rw))} | {fmt(vals(rc))} '
          f'| {paired(rw, tr)} | {paired(rw, rc)} |')
