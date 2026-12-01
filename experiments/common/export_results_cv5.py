"""Read-only export of every aggregated thesis result as ONE long CSV on stdout.

Run from the result root after experiments/common/results_all.py has written results_all.csv there:
    cd $SRFAMAP_RESULTS && PYTHONPATH=<repository> python -m experiments.common.export_results_cv5 > results_cv5.csv

Rows (column `section`):
  kar_roar  one row per finished KAR/ROAR condition and per base model, from results_all.csv:
            tree, split, map, mode, strategy, share, metric='MCC', value = absolute test MCC.
  xai       one row per tree, split, map and XAI metric, from the per-image tables
            faithfulness_smm.csv (SRFAMap), faithfulness_rs_bw1_r3.csv (sliding RFAM ranks 1-3)
            and faithfulness_vuong_p7.csv (Vuong ranks 1-3): value = per-split median over test
            images, mean = per-split mean, n_valid = non-NaN images, n_images = images in the file.
Per-image XAI values are not exported (pooled medians need them; use xai_table.py).
Same trees as results_all.py / xai_table.py; 'both' is not in results_all.csv.
"""
import glob
import sys

import pandas as pd

TREES = ['liver_logit', 'liver_masked_logit', 'raw_tuberculosis_logit', 'tuberculosis_masked_logit',
         'kermany_pneumonia_gl64', 'bloodmnist_pool_gl64']
METRICS = [('FaithfulnessEstimate', 'FE'), ('FaithfulnessEstimateSpearman', 'FE Spearman'),
           ('Sparseness', 'Sparseness'), ('RelativeInputStability', 'RIS')]
SOURCES = [('SRFAMap', 'smm', ['SMM']), ('RFAM', 'rs_bw1_r3', ['AMM1', 'AMM2', 'AMM3']),
           ('Vuong', 'vuong_p7', ['AMM1', 'AMM2', 'AMM3'])]
COLS = ['section', 'tree', 'split', 'map', 'mode', 'strategy', 'share', 'metric', 'value', 'mean',
        'n_valid', 'n_images']

k = pd.read_csv('results_all.csv')
k = k.rename(columns={'mcc': 'value'}).assign(section='kar_roar', metric='MCC')

rows = []
for tree in TREES:
    for name, tag, prefixes in SOURCES:
        for f in sorted(glob.glob(f'{tree}/*/faithfulness_{tag}.csv')):
            split = int(f.split('/')[1])
            t = pd.read_csv(f, sep=';', index_col=0)
            for p in prefixes:
                label = name if p == 'SMM' else f'{name}{p[-1]}'
                for col, short in METRICS:
                    c = t.get(f'{p}_{col}')
                    if c is None:
                        continue
                    rows.append({'section': 'xai', 'tree': tree, 'split': split, 'map': label,
                                 'metric': short, 'value': c.median(), 'mean': c.mean(),
                                 'n_valid': int(c.notna().sum()), 'n_images': len(c)})
x = pd.DataFrame(rows)

out = pd.concat([k, x], ignore_index=True).reindex(columns=COLS)
out = out.sort_values(['section', 'tree', 'map', 'mode', 'strategy', 'share', 'metric', 'split'],
                      na_position='first')
for c in ('split', 'share', 'n_valid', 'n_images'):
    out[c] = out[c].astype('Int64')
out.to_csv(sys.stdout, index=False, float_format='%.6g', lineterminator='\n')
