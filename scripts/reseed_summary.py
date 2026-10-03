"""Summarise a re-seed audit (scripts/reseed_unit.sh).

For every training that was re-seeded, compares the ORIGINAL test MCC with the test
MCCs of its fresh-seed re-runs. Low scorers (original <= threshold) are reported against
the control group (re-seeded although above the threshold): the controls give the
ordinary seed-to-seed spread, so a low scorer is only "an init effect" if its re-seeds
move further than that spread would explain.

Usage: python scripts/reseed_summary.py [src_root] [reseed_root] [dataset] [threshold]
"""
import glob
import json
import os
import statistics as st
import sys

H = os.path.expanduser('~')
DATASET = sys.argv[3] if len(sys.argv) > 3 else 'liver'
SRC = sys.argv[1] if len(sys.argv) > 1 else f'{H}/results_{DATASET}_v2'
OUT = sys.argv[2] if len(sys.argv) > 2 else f'{H}/results_{DATASET}_v2_reseed'
THRESH = float(sys.argv[4]) if len(sys.argv) > 4 else 0.3


def mcc(path):
    try:
        with open(path) as f:
            return json.load(f)['mcc']
    except (OSError, ValueError, KeyError):
        return None


def collect(kind):
    """{(split, name): (original, [reseed mccs])} for kind 'base' or 'cond'."""
    rows = {}
    for attempt_dir in sorted(glob.glob(f'{OUT}/{kind}_a*/{DATASET}')):
        pattern = '*/test.json' if kind == 'base' else '*/*/test.json'
        for f in glob.glob(f'{attempt_dir}/{pattern}'):
            rel = os.path.relpath(os.path.dirname(f), attempt_dir).replace('\\', '/')
            split, _, name = rel.partition('/')
            orig = mcc(f'{SRC}/{DATASET}/{rel}/test.json')
            rows.setdefault((int(split), name or 'base'), (orig, []))[1].append(mcc(f))
    return rows


def describe(label, rows):
    if not rows:
        print(f'{label}: none')
        return
    deltas = [st.mean(r) - o for o, r in rows.values() if o is not None and r]
    lifted = sum(1 for o, r in rows.values() if r and max(r) > THRESH)
    all_low = sum(1 for o, r in rows.values() if r and max(r) <= THRESH)
    spread = [max(r + [o]) - min(r + [o]) for o, r in rows.values() if o is not None and r]
    print(f'{label}: n={len(rows)}  mean(reseed) - original: {st.mean(deltas):+.3f} '
          f'(median {st.median(deltas):+.3f})  range across seeds incl. original: '
          f'median {st.median(spread):.3f}, max {max(spread):.3f}  '
          f'any reseed > {THRESH}: {lifted}  all reseeds <= {THRESH}: {all_low}')


base = collect('base')
print(f'== BASE MODELS (test MCC; original vs re-seeds)\n{"split":<6}{"original":<10}reseeds')
for (split, _), (o, r) in sorted(base.items()):
    flag = '  <= thresh' if o is not None and o <= THRESH else ''
    print(f'{split:<6}{o if o is None else round(o, 3)!s:<10}{[round(x, 3) for x in r]}{flag}')
describe('base, original <= thresh', {k: v for k, v in base.items() if v[0] is not None and v[0] <= THRESH})
describe('base, original >  thresh', {k: v for k, v in base.items() if v[0] is not None and v[0] > THRESH})

cond = collect('cond')
low = {k: v for k, v in cond.items() if v[0] is not None and v[0] <= THRESH}
ctl = {k: v for k, v in cond.items() if v[0] is not None and v[0] > THRESH}
print('\n== RETRAIN CONDITIONS')
describe('low scorers ', low)
describe('controls    ', ctl)
for arm in ('keep_', 'retrained_'):
    for sign in ('postop', 'random-control', 'least-attributed', 'both'):
        sub = {k: v for k, v in low.items() if k[1].startswith(arm) and f'_{sign}_p' in k[1]}
        if sub:
            describe(f'  low {arm[:-1]:<9} {sign:<17}', sub)
