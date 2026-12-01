"""Render the CSV written by export_results_cv5.py as a Markdown report.

usage: python -m experiments.common.render_results_md <results_cv5_*.csv> [out.md]   (default: same name, .md)

Per tree:
  - base MCC: mean over splits (n);
  - KAR/ROAR grid: rows map x mode x strategy, columns shares, cells "mean (n splits)" of the
    absolute test MCC;
  - XAI metrics: per map, the mean over splits of the per-split median (n splits), and the valid
    share of RIS / FE images. Pooled per-image medians (xai_table.py) can differ slightly.
"""
import os
import sys

import pandas as pd

TREES = ['liver_logit', 'liver_masked_logit', 'raw_tuberculosis_logit', 'tuberculosis_masked_logit',
         'kermany_pneumonia_gl64', 'bloodmnist_pool_gl64']
MAPS = ['SRFAMap', 'RFAM1', 'RFAM2', 'RFAM3', 'Vuong1', 'Vuong2', 'Vuong3', 'Occlusion']
ST = {'postop': 'top', 'random-control': 'random', 'least-attributed': 'least'}
SHARES = [10, 30, 50, 70, 90, 100]
XAI = ['FE', 'FE Spearman', 'Sparseness', 'RIS']

src = sys.argv[1]
dst = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(src)[0] + '.md'
d = pd.read_csv(src)
k = d[d.section == 'kar_roar']
x = d[d.section == 'xai']


def cell(v):
    return f'{v.mean():.3f} ({len(v)})' if len(v) else ''


out = [f'# cv5 results ({os.path.basename(src)})', '',
       'Absolute test MCC, cells "mean (n splits)" over the finished splits. XAI: mean '
       'over splits of the per-split median over test images (n splits).', '']
for t in TREES:
    kt, xt = k[k.tree == t], x[x.tree == t]
    if kt.empty and xt.empty:
        continue
    out += [f'## {t}', '']
    b = kt[kt['map'] == 'base']['value']
    if len(b):
        out += [f'base MCC: {cell(b)}', '']
    c = kt[kt['map'] != 'base']
    if not c.empty:
        out += ['| map | mode | strategy | ' + ' | '.join(f'p{s}' for s in SHARES) + ' |',
                '|---|---|---|' + '---:|' * len(SHARES)]
        for m in MAPS:
            for mode in ('KAR', 'ROAR'):
                for s, lab in ST.items():
                    r = c[(c['map'] == m) & (c['mode'] == mode) & (c['strategy'] == s)]
                    if r.empty:
                        continue
                    cells = [cell(r[r['share'] == sh]['value']) for sh in SHARES]
                    out.append(f'| {m} | {mode} | {lab} | ' + ' | '.join(cells) + ' |')
        out.append('')
    if not xt.empty:
        out += ['XAI metrics:', '',
                '| map | ' + ' | '.join(XAI) + ' | FE valid | RIS valid |',
                '|---|' + '---:|' * (len(XAI) + 2)]
        for m in MAPS:
            r = xt[xt['map'] == m]
            if r.empty:
                continue
            cells = []
            for met in XAI:
                v = r[r.metric == met]['value'].dropna()
                fmt = '{:.3g}' if met == 'RIS' else '{:.3f}'
                cells.append(f'{fmt.format(v.mean())} ({len(v)})' if len(v) else '')
            for met in ('FE', 'RIS'):
                v = r[r.metric == met]
                cells.append(f'{v.n_valid.sum() / v.n_images.sum():.0%}' if v.n_images.sum() else '')
            out.append(f'| {m} | ' + ' | '.join(cells) + ' |')
        out.append('')

with open(dst, 'w', encoding='utf-8', newline='\n') as f:
    f.write('\n'.join(out))
print(dst)
