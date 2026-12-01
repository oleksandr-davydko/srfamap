"""Single-feature (isolated rank-1) SRFAMap KAR vs whole-model SRFAMap KAR at 10% and 100% (read-only):
test MCC per tree, share and strategy (mean ± SD, n) and the paired difference over splits. Trees of
pipeline_thesis.json: <root>/<tree> and <root>/isolate_feature/<tree>.

    python -m experiments.exp7_single_feature.isolate_feature_summary [root]   (default $SRFAMAP_RESULTS)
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
    base = [m for s in range(20) if (m := mcc(f'{ISO}/{tree}/{s}/test.json')) is not None]
    print(f'base model test MCC: {fmt(base)}')
    print('| share | strategy | single-feature | whole-model, same splits | paired diff (single - whole) |')
    for share in (10, 100):
        for name, label in STRATS:
            iso, whole, diff, splits = [], [], [], []
            for s in range(20):
                a = mcc(f'{ISO}/{tree}/{s}/keep_{name}_p{share}/test.json')
                if a is None:
                    continue
                b = mcc(f'{BASE}/{tree}/{s}/keep_{name}_p{share}/test.json')
                iso.append(a)
                splits.append(s)
                if b is not None:
                    whole.append(b)
                    diff.append(a - b)
            print(f'| {share}% | {label} | {fmt(iso)} | {fmt(whole)} | {fmt(diff)} |'
                  + (f' splits {splits}' if 0 < len(splits) < 20 else ''))
    print()
