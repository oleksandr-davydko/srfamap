"""Liver ROI at 64 vs 256 grey levels (read-only): test MCC per cell (mean ± SD (median), n), plus
paired differences over the splits both trees have. Trees liver_masked_gl64 and liver_masked_logit
of pipeline_thesis.json.

    python -m experiments.exp6_grey_levels.liver_grey_levels_report [root]   (default $SRFAMAP_RESULTS)
"""
import json
import os
import statistics as st
import sys

from experiments.paths import RESULTS

B = sys.argv[1] if len(sys.argv) > 1 else RESULTS
TREES = {'64': f'{B}/liver_masked_gl64', '256': f'{B}/liver_masked_logit'}
ROWS = [('base model (no removal)', None),
        ('SRFAMap KAR 10% top', 'keep_postop_p10'),
        ('RFAM rank 1 KAR 10% top', 'keep_rfam1_rs_bw1_r3_postop_p10'),
        ('SRFAMap KAR 10% random (256 only)', 'keep_random-control_p10'),
        ('RFAM rank 1 KAR 10% random (256 only)', 'keep_rfam1_rs_bw1_r3_random-control_p10')]


def mcc(tree, cond, split):
    p = f'{TREES[tree]}/{split}/{cond + "/" if cond else ""}test.json'
    if not os.path.exists(p):
        return None
    return json.load(open(p))['mcc']


def fmt(v):
    if not v:
        return 'n=0'
    sd = st.stdev(v) if len(v) > 1 else 0
    return f'{st.mean(v):.3f} ± {sd:.3f} (median {st.median(v):.3f}, n={len(v)})'


print('| cell | 64 levels | 256 levels | paired 64 − 256 (mean, n, 64 higher) |')
print('|---|---|---|---|')
for label, cond in ROWS:
    a = {s: mcc('64', cond, s) for s in range(20)}
    b = {s: mcc('256', cond, s) for s in range(20)}
    va = [x for x in a.values() if x is not None]
    vb = [x for x in b.values() if x is not None]
    pairs = [a[s] - b[s] for s in range(20) if a[s] is not None and b[s] is not None]
    pd = f'{st.mean(pairs):+.3f}, n={len(pairs)}, {sum(d > 0 for d in pairs)}/{len(pairs)}' if pairs else '-'
    print(f'| {label} | {fmt(va)} | {fmt(vb)} | {pd} |')
