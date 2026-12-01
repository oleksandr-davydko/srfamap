"""Single-feature SRFAMap KAR vs sliding RFAM rank-1 KAR (keep_rfam1_rs_bw1_r3_*) on the same splits
(read-only). Trees of pipeline_thesis.json: <root>/<tree> and <root>/isolate_feature/<tree>.

    python -m experiments.exp7_single_feature.isolate_feature_vs_rfam [root]   (default $SRFAMAP_RESULTS)
"""
import json
import os
import statistics as st
import sys

from experiments.paths import RESULTS

BASE = sys.argv[1] if len(sys.argv) > 1 else RESULTS
ISO = os.path.join(BASE, 'isolate_feature')
TREES = ['liver_logit', 'liver_masked_logit', 'raw_tuberculosis_logit', 'tuberculosis_masked_logit',
         'kermany_pneumonia_gl64', 'bloodmnist_pool_gl64']
STRATS = [('postop', 'top'), ('random-control', 'random'), ('least-attributed', 'bottom')]


def mcc(path):
    try:
        return json.load(open(path))['mcc']
    except Exception:
        return None


def fmt(v):
    if not v:
        return '-'
    sd = st.stdev(v) if len(v) > 1 else 0.0
    return f'{st.mean(v):.3f} ± {sd:.3f} (n={len(v)})'


for tree in TREES:
    print(f'## {tree}')
    print('| share | strategy | single-feature SRFAMap | RFAM AMM rank 1, same splits | paired diff (single - RFAM) |')
    for share in (10, 100):
        for name, label in STRATS:
            iso, rfam, diff = [], [], []
            for s in range(20):
                a = mcc(f'{ISO}/{tree}/{s}/keep_{name}_p{share}/test.json')
                if a is None:
                    continue
                iso.append(a)
                b = mcc(f'{BASE}/{tree}/{s}/keep_rfam1_rs_bw1_r3_{name}_p{share}/test.json')
                if b is not None:
                    rfam.append(b)
                    diff.append(a - b)
            vu, vdiff = [], []
            for s in range(20):
                a = mcc(f'{ISO}/{tree}/{s}/keep_{name}_p{share}/test.json')
                b = mcc(f'{BASE}/{tree}/{s}/keep_rfam1_vuong_p7_{name}_p{share}/test.json')
                if a is not None and b is not None:
                    vu.append(b)
                    vdiff.append(a - b)
            print(f'| {share}% | {label} | {fmt(iso)} | {fmt(rfam)} | {fmt(diff)} | vuong {fmt(vu)} | {fmt(vdiff)} |')
    print()
