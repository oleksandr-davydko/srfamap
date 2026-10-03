"""Compare checkpoint-selection criteria from scripts/base_seed_sweep.sh runs.

Per split: test MCC on every seed under each criterion. Then, per criterion: mean test
MCC, the within-split seed SD (training randomness -- the quantity to minimise), and the
correlation between the selected checkpoint's dev score and its test MCC. Attempt k
shares its seed across criteria, so the paired difference is reported too.

Usage: python scripts/base_seed_sweep_summary.py [sweep_root] [dataset]
"""
import glob
import json
import os
import statistics as st
import sys

DATASET = sys.argv[2] if len(sys.argv) > 2 else 'liver'
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(f'~/results_{DATASET}_v2_seedsweep')


def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


runs = {}   # criterion -> split -> attempt -> (test_mcc, dev_mcc, dev_loss)
for d in glob.glob(f'{OUT}/*_a*/{DATASET}/*/test.json'):
    parts = d.replace('\\', '/').split('/')
    crit, attempt = parts[-4].rsplit('_a', 1)
    t, v = load(d), load(d.replace('test.json', 'validation.json'))
    runs.setdefault(crit, {}).setdefault(int(parts[-2]), {})[int(attempt)] = (
        t['mcc'], v['mcc'] if v else None, v.get('loss') if v else None,
        v.get('epoch') if v else None)

crits = sorted(runs)
splits = sorted({s for c in crits for s in runs[c]})
print("split " + " | ".join(f"{c:^34}" for c in crits))
for s in splits:
    cells = []
    for c in crits:
        r = runs[c].get(s, {})
        cells.append(' '.join(f'{r[a][0]:+.2f}' for a in sorted(r)).ljust(34))
    print(f'{s:<5} ' + ' | '.join(cells))


def corr(a, b):
    if len(a) < 3 or st.pstdev(a) == 0 or st.pstdev(b) == 0:
        return float('nan')
    ma, mb = st.mean(a), st.mean(b)
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (len(a) * st.pstdev(a) * st.pstdev(b))


print()
for c in crits:
    sds = [st.pstdev([v[0] for v in r.values()]) for r in runs[c].values() if len(r) > 1]
    tests = [v[0] for r in runs[c].values() for v in r.values()]
    devm = [(v[1], v[0]) for r in runs[c].values() for v in r.values() if v[1] is not None]
    devl = [(v[2], v[0]) for r in runs[c].values() for v in r.values() if v[2] is not None]
    print(f'{c:<9} runs={len(tests):<4} mean test MCC {st.mean(tests):.3f}  '
          f'MCC==0 {sum(abs(t) < 1e-9 for t in tests):<3} '
          f'within-split seed SD: mean {st.mean(sds):.3f} median {st.median(sds):.3f} '
          f'max {max(sds):.3f}  corr(dev MCC, test) {corr(*zip(*devm)):+.2f}  '
          + (f'corr(dev loss, test) {corr(*zip(*devl)):+.2f}' if devl else '')
          + (f'  selected epoch median {st.median(ep):.0f}' if (ep := [
              v[3] for r in runs[c].values() for v in r.values() if v[3] is not None]) else ''))

baseline = 'mcc' if 'mcc' in runs else crits[0]
for b in crits:
    if b == baseline:
        continue
    a = baseline
    diffs = [runs[b][s][k][0] - runs[a][s][k][0] for s in splits
             for k in set(runs[a].get(s, {})) & set(runs[b].get(s, {}))]
    if diffs:
        print(f'paired (same seed) {b} - {a}: n={len(diffs)} mean {st.mean(diffs):+.3f} '
              f'median {st.median(diffs):+.3f} {b} better {sum(d > 0 for d in diffs)}, '
              f'worse {sum(d < 0 for d in diffs)}, equal {sum(d == 0 for d in diffs)}')
