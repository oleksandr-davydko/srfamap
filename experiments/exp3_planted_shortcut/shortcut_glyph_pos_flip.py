"""liver_masked_shortcut16fatty1, split 0: number of glyph pixels (of 72) under positive SRFAMap
attribution per fatty test image vs whether its prediction flips when the glyph is removed.
Reads the flip flags from glyph_flip.csv (shortcut_glyph_flip.py) and the raw test maps; no model.
Reports point-biserial r, Spearman, AUC, the same with each patient's mean removed, and per
patient. Adds the count to the CSV as n_glyph_pos.

    python -m experiments.exp3_planted_shortcut.shortcut_glyph_pos_flip
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from experiments import paths
from data.datasets import load_dataset_with_heldout_test, SHORTCUT_VALUE

E = 'liver_masked_shortcut16fatty1'
D = os.path.join(paths.RESULTS, f'results_{E}', E, '0')
_, _, planted, _, _, _ = load_dataset_with_heldout_test('liver_fatty_masked_shortcut16fatty1',
                                                        paths.DATA, 0)
sal = np.load(f'{D}/maps/test_saliency_raw.npy')
df = pd.read_csv(f'{D}/glyph_flip.csv')
df['n_glyph_pos'] = [int((sal[i][planted[i] == SHORTCUT_VALUE] > 0).sum()) for i in df.test_index]
df.to_csv(f'{D}/glyph_flip.csv', index=False)

print(f'glyph px under positive attribution (of 72): flip=1 mean {df.n_glyph_pos[df.flip == 1].mean():.1f},'
      f' flip=0 mean {df.n_glyph_pos[df.flip == 0].mean():.1f}')
r, p = stats.pointbiserialr(df.flip, df.n_glyph_pos)
rho, prho = stats.spearmanr(df.n_glyph_pos, df.flip)
print(f'all 60: point-biserial r {r:+.3f} (p {p:.3g}), Spearman {rho:+.3f} (p {prho:.3g}),'
      f' AUC {roc_auc_score(df.flip, df.n_glyph_pos):.3f}')
print('  vs margin drop: Spearman %+.3f (p %.3g)' % tuple(stats.spearmanr(df.n_glyph_pos, df.margin_drop)))
c = df.n_glyph_pos - df.groupby('patient').n_glyph_pos.transform('mean')
f = df.flip - df.groupby('patient').flip.transform('mean')
mixed = df.groupby('patient').flip.transform('nunique') > 1      # patients with both outcomes
print(f'within patient (means removed): Pearson with flip {np.corrcoef(c, f)[0, 1]:+.3f};'
      f' patients with both outcomes: {df[mixed].patient.unique().tolist()}')
print('\nper patient')
print(df.groupby('patient').agg(flips=('flip', 'sum'), frames=('flip', 'size'),
                                n_glyph_pos=('n_glyph_pos', 'mean'),
                                n_glyph_pos_min=('n_glyph_pos', 'min'),
                                n_glyph_pos_max=('n_glyph_pos', 'max')).round(1).to_string())
for p, g in df[mixed].groupby('patient'):
    print(f'patient {p}: n_glyph_pos of flipped frame(s) {g.n_glyph_pos[g.flip == 1].tolist()},'
          f' others {sorted(g.n_glyph_pos[g.flip == 0].tolist())}')
