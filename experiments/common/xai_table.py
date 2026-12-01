"""All XAI metrics of the thesis trees in one table (read-only): per tree and map, the per-image median
of each metric pooled over the splits that have it, with splits and images; FE and RIS with their valid
(non-NaN) share. Rows: SRFAMap (faithfulness_smm.csv), sliding RFAM ranks 1-3 (faithfulness_rs_bw1_r3.csv,
AMM1-3), Vuong RFAM ranks 1-3 (faithfulness_vuong_p7.csv).

    python -m experiments.common.xai_table [root]   (default $SRFAMAP_RESULTS)
"""
import glob
import os
import sys

import pandas as pd

from experiments.paths import RESULTS

os.chdir(sys.argv[1] if len(sys.argv) > 1 else RESULTS)

pd.set_option('display.width', 250)
TREES = ['liver_logit', 'liver_masked_logit', 'raw_tuberculosis_logit', 'tuberculosis_masked_logit',
         'kermany_pneumonia_gl64', 'bloodmnist_pool_gl64']
METRICS = ['FaithfulnessEstimate', 'FaithfulnessEstimateSpearman', 'Sparseness', 'RelativeInputStability']
SHORT = ['FE', 'FE Spearman', 'Sparseness', 'RIS']
SOURCES = [('SRFAMap', 'smm', ['SMM']), ('RFAM', 'rs_bw1_r3', ['AMM1', 'AMM2', 'AMM3']),
           ('Vuong', 'vuong_p7', ['AMM1', 'AMM2', 'AMM3'])]
rows = []
for tree in TREES:
    for name, file_tag, prefixes in SOURCES:
        files = sorted(glob.glob(f'{tree}/*/faithfulness_{file_tag}.csv'))
        if not files:
            continue
        t = pd.concat([pd.read_csv(f, sep=';', index_col=0) for f in files])
        for p in prefixes:
            label = name if p == 'SMM' else f'{name}{p[-1]}'
            row = {'tree': tree, 'map': label, 'splits': len(files), 'images': len(t)}
            for m, s in zip(METRICS, SHORT):
                c = t[f'{p}_{m}']
                row[s] = c.median()
                if s == 'FE':
                    row['FE valid'] = c.notna().mean()
            row['RIS valid'] = t[f'{p}_RelativeInputStability'].notna().mean()
            rows.append(row)
d = pd.DataFrame(rows).set_index(['tree', 'map'])
fmt = {'FE': '{:.3f}', 'FE Spearman': '{:.3f}', 'Sparseness': '{:.3f}', 'RIS': '{:.3g}',
       'FE valid': '{:.0%}', 'RIS valid': '{:.0%}'}
for c, f in fmt.items():
    d[c] = d[c].map(lambda v, f=f: f.format(v) if pd.notna(v) else '')
print(d[['splits', 'images', 'FE', 'FE valid', 'FE Spearman', 'Sparseness', 'RIS', 'RIS valid']].to_string())
