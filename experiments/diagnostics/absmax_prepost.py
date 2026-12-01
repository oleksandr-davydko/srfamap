"""SRFAMap KAR/ROAR before vs after the scaling fix (map / max|att| instead of / max att).

Old = main v3 grid (<R>/<dataset>/<split>), new = <R>/final_21_10_2026/results_<dataset>_absmax.
Same base models, same splits, only the SRFAMap maps differ. Liver: splits with base MCC 0 dropped.

    python -m experiments.diagnostics.absmax_prepost <R = folder of the v3 result trees> <out.md>
"""
import json, sys
import numpy as np
from scipy.stats import wilcoxon

R, OUT = sys.argv[1:3]
SH = [10, 30, 50, 70, 90]
ST = [('postop', 'top'), ('both', 'both'), ('random-control', 'random'), ('least-attributed', 'bottom')]
DS = ['liver', 'liver_masked', 'kermany_pneumonia', 'tuberculosis_masked', 'bloodmnist', 'raw_tuberculosis']


def mcc(p):
    try:
        return float(json.load(open(p))['mcc'])
    except Exception:
        return None


def p_of(x):
    try:
        return wilcoxon(x).pvalue
    except ValueError:
        return float('nan')


def cell(x, pv):
    b = '**' if pv < 0.05 else ''
    return f'{b}{np.mean(x):+.3f}{b} (p={pv:.2g})'


L = ['# SRFAMap before vs after the scaling fix', '',
     'Mean test MCC per share, old → new (same models and splits; only the SRFAMap map changes). '
     'Contrasts: mean over splits, Wilcoxon p; bold p < 0.05.', '']
for ds in DS:
    old = lambda s, n: f'{R}/{ds}/{s}/{n}/test.json'
    new = lambda s, n: f'{R}/final_21_10_2026/results_{ds}_absmax/{ds}_absmax/{s}/{n}/test.json'
    base = {s: mcc(f'{R}/{ds}/{s}/test.json') for s in range(20)}
    splits = [s for s in range(20) if base[s] not in (None, 0)]
    dropped = [s for s in range(20) if base[s] == 0]
    L += [f'## {ds}: n = {len(splits)} splits' + (f' (dropped {dropped}: base MCC 0)' if dropped else '')
          + f', base MCC {np.mean([base[s] for s in splits]):.3f}', '']
    for d, lab in (('keep', 'KAR'), ('retrained', 'ROAR')):
        L += [f'**{lab}**', '', '| strategy | ' + ' | '.join(f'p{p}' for p in SH) + ' |', '|---|' + '---|' * len(SH)]
        val = {}
        for st, short in ST:
            cells = []
            for p in SH:
                n = f'{d}_{st}_p{p}'
                pairs = [(mcc(old(s, n)), mcc(new(s, n))) for s in splits]
                pairs = [(a, b) for a, b in pairs if a is not None and b is not None]
                val[st, p] = {s: (mcc(old(s, n)), mcc(new(s, n))) for s in splits}
                a, b = np.array(pairs).T
                cells.append(f'{a.mean():.3f} → {b.mean():.3f}' + ('' if len(pairs) == len(splits) else f' (n{len(pairs)})'))
            L.append(f'| {short} | ' + ' | '.join(cells) + ' |')
        for other, short in (('random-control', 'top − random'), ('least-attributed', 'top − bottom')):
            for k, name in ((0, 'old'), (1, 'new')):
                cells = []
                for p in SH:
                    x = [val['postop', p][s][k] - val[other, p][s][k] for s in splits
                         if None not in (val['postop', p][s][k], val[other, p][s][k])]
                    cells.append(cell(x, p_of(x)))
                L.append(f'| {short}, {name} | ' + ' | '.join(cells) + ' |')
        cells = []
        for p in SH:
            x = [val['postop', p][s][1] - val['postop', p][s][0] for s in splits if None not in val['postop', p][s]]
            cells.append(cell(x, p_of(x)))
        L += [f'| top: new − old | ' + ' | '.join(cells) + ' |', '']
text = '\n'.join(L) + '\n'
open(OUT, 'w', encoding='utf-8').write(text)
print(text)
