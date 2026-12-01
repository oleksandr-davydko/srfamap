"""All finished KAR/ROAR conditions of the thesis trees (read-only): absolute test MCC, mean (n splits)
per tree, map, share and strategy, plus the base models. Writes results_all.csv (long format, read by
export_results_cv5.py) into the result root and prints one table per share.

    python -m experiments.common.results_all [root]   (default $SRFAMAP_RESULTS)
"""
import glob
import json
import os
import re
import sys

import pandas as pd

from experiments.paths import RESULTS

os.chdir(sys.argv[1] if len(sys.argv) > 1 else RESULTS)

pd.set_option('display.width', 300)
pd.set_option('display.max_columns', 20)
TREES = ['liver_logit', 'liver_masked_logit', 'raw_tuberculosis_logit', 'tuberculosis_masked_logit',
         'kermany_pneumonia_gl64', 'bloodmnist_pool_gl64']
STRATS = ['postop', 'random-control', 'least-attributed']
MAPS = ['SRFAMap', 'RFAM1', 'RFAM2', 'RFAM3', 'Vuong1', 'Vuong2', 'Vuong3', 'Occlusion']
PAT = re.compile(r'(keep|retrained)_(?:(occ)_|rfam(\d)_(rs_bw1_r3|vuong_p7)_)?(postop|random-control|least-attributed)_p(\d+)$')
rows = []
for t in TREES:
    for f in (p.replace(os.sep, '/') for p in glob.glob(f'{t}/*/*/test.json')):
        split, cond = f.split('/')[-3], f.split('/')[-2]
        m = PAT.match(cond)
        if not m:
            continue
        mp = 'Occlusion' if m[2] else (('RFAM' if m[4] == 'rs_bw1_r3' else 'Vuong') + m[3]) if m[3] else 'SRFAMap'
        rows.append({'tree': t, 'split': int(split), 'map': mp, 'mode': 'KAR' if m[1] == 'keep' else 'ROAR',
                     'strategy': m[5], 'share': int(m[6]), 'mcc': json.load(open(f))['mcc']})
for t in TREES:
    for f in (p.replace(os.sep, '/') for p in glob.glob(f'{t}/*/test.json')):
        rows.append({'tree': t, 'split': int(f.split('/')[-2]), 'map': 'base', 'mode': 'base',
                     'strategy': '', 'share': 0, 'mcc': json.load(open(f))['mcc']})
d = pd.DataFrame(rows)
d.to_csv('results_all.csv', index=False)
base = d[d['map'] == 'base'].groupby('tree')['mcc'].agg(['mean', 'count'])
print('BASE')
for t in TREES:
    if t in base.index:
        print(f'  {t:28s} {base.loc[t, "mean"]:.3f} ({base.loc[t, "count"]})')
c = d[d['map'] != 'base'].copy()
c['col'] = c['mode'] + ' ' + c['strategy']
cols = [f'{a} {s}' for a in ('KAR', 'ROAR') for s in STRATS]
for share in sorted(c['share'].unique()):
    s = c[c['share'] == share]
    tab = s.pivot_table(index=['tree', 'map'], columns='col', values='mcc',
                        aggfunc=lambda g: f'{g.mean():.3f} ({len(g)})').reindex(columns=cols)
    tab = tab.reindex([(t, m) for t in TREES for m in MAPS if (t, m) in tab.index])
    print(f'\nSHARE {share}%')
    print(tab.fillna('').to_string())
