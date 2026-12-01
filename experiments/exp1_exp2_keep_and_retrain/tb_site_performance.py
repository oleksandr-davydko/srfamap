"""Base-model test performance on the TB data, separately for each origin site.

Reads <tree>/<split>/test_predictions.csv (written by --step predict) and the row -> site
map of tb_site_map.py, and reports per site and per split: test images (TB / normal),
accuracy, sensitivity, specificity and MCC; then the mean over splits and the pooled
figures over all splits' test images. The all-sites MCC is checked against test.json.

    python -m experiments.exp1_exp2_keep_and_retrain.tb_site_performance <site map csv> <tree> [<tree> ...] [--out file.md]
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import matthews_corrcoef


def scores(df):
    y, p = df.label.to_numpy(), df.predicted.to_numpy()
    tp, tn = int(((y == 1) & (p == 1)).sum()), int(((y == 0) & (p == 0)).sum())
    pos, neg = int((y == 1).sum()), int((y == 0).sum())
    return {'n': len(df), 'tb': pos, 'normal': neg,
            'accuracy': (tp + tn) / len(df) if len(df) else np.nan,
            'sensitivity': tp / pos if pos else np.nan,
            'specificity': tn / neg if neg else np.nan,
            'mcc': matthews_corrcoef(y, p) if len(set(y)) > 1 or len(set(p)) > 1 else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('site_map')
    ap.add_argument('trees', nargs='+')
    ap.add_argument('--out')
    a = ap.parse_args()
    sites = pd.read_csv(a.site_map).set_index('row')['site']
    L = []
    for tree in a.trees:
        per, pooled = [], []
        for s in sorted((d for d in os.listdir(tree) if d.isdigit()), key=int):
            f = f'{tree}/{s}/test_predictions.csv'
            if not os.path.exists(f):
                continue
            df = pd.read_csv(f)
            df['site'] = sites.loc[df.ImageId].to_numpy()
            ref = json.load(open(f'{tree}/{s}/test.json'))['mcc']
            got = matthews_corrcoef(df.label, df.predicted)
            assert abs(ref - got) < 1e-9, f'{tree}/{s}: predictions give MCC {got}, test.json {ref}'
            df['split'] = int(s)
            pooled.append(df)
            for site, g in [('all', df)] + list(df.groupby('site')):
                per.append(dict(split=int(s), site=site, **scores(g)))
        P = pd.DataFrame(per)
        allp = pd.concat(pooled)
        L += [f'## {os.path.basename(tree.rstrip("/"))} ({P.split.nunique()} splits)', '',
              '| site | test images per split (TB / normal) | MCC mean ± sd over splits | accuracy | sensitivity | specificity | pooled MCC | pooled sens / spec |',
              '|---|---|---|---|---|---|---|---|']
        for site in ['all', 'Shenzhen', 'Montgomery']:
            q = P[P.site == site]
            g = allp if site == 'all' else allp[allp.site == site]
            pool = scores(g)
            L.append(f'| {site} | {q.n.mean():.1f} ({q.tb.mean():.1f} / {q.normal.mean():.1f}) | '
                     f'{q.mcc.mean():.3f} ± {q.mcc.std():.3f} | {q.accuracy.mean():.3f} | '
                     f'{np.nanmean(q.sensitivity):.3f} | {np.nanmean(q.specificity):.3f} | '
                     f'{pool["mcc"]:.3f} | {pool["sensitivity"]:.3f} / {pool["specificity"]:.3f} |')
        L += ['', 'Per split MCC (Shenzhen / Montgomery, n test images):', '']
        w = P.pivot(index='split', columns='site', values='mcc')
        n = P.pivot(index='split', columns='site', values='n')
        L += [f'- split {s}: all {w.loc[s, "all"]:.3f} (n{n.loc[s, "all"]}); Shenzhen {w.loc[s, "Shenzhen"]:.3f} (n{n.loc[s, "Shenzhen"]}); '
              f'Montgomery {w.loc[s, "Montgomery"]:.3f} (n{n.loc[s, "Montgomery"]})' for s in w.index]
        L.append('')
    text = '\n'.join(L)
    print(text)
    if a.out:
        open(a.out, 'w', encoding='utf-8').write(text + '\n')


if __name__ == '__main__':
    main()
