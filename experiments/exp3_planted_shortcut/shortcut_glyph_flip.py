"""Per fatty test image of liver_masked_shortcut16fatty1 (split 0): does the SRFAMap attribution on
the glyph predict whether removing the glyph flips the model's prediction?

For each fatty test image: glyph attribution (sum over the 72 glyph pixels of the raw test map;
also scaled by the image's max|att| and as a share of the image's total positive attribution),
the glyph's mean percentile among tissue pixels, and from the saved model the logit margin
(fatty - healthy) with the glyph and with it removed (pixels restored to liver_masked).
flip = prediction changes from fatty to healthy. Reports point-biserial (Pearson with the 0/1
flag) and Spearman correlations, with the margin drop as a continuous target too, and writes
glyph_flip.csv to the split dir. CPU only.

    python -m experiments.exp3_planted_shortcut.shortcut_glyph_flip
"""
import os
import numpy as np
import pandas as pd
import torch
from scipy import stats

from experiments import paths
from radiomics_saliency import config
config.device = torch.device('cpu')
config.mlp_hidden_size, config.mlp_hidden_layers = 128, 4          # pipeline.command() settings
from data.datasets import load_dataset_with_heldout_test, load_liver_masked, SHORTCUT_VALUE
from radiomics_saliency.feature_extraction import generate_features
from radiomics_saliency.models import get_model
from radiomics_saliency.steps.features import build_extraction_parameters

E = 'liver_masked_shortcut16fatty1'
D = os.path.join(paths.RESULTS, f'results_{E}', E, '0')
DATA = paths.DATA
_, _, planted, y, rows, _ = load_dataset_with_heldout_test('liver_fatty_masked_shortcut16fatty1', DATA, 0)
_, _, plain, _, _, _ = load_dataset_with_heldout_test('liver_fatty_masked', DATA, 0)
_, _, groups = load_liver_masked(DATA)
y = np.asarray(y).ravel()
fatty = np.flatnonzero(y == 1)
sal = np.load(f'{D}/maps/test_saliency_raw.npy').astype(np.float64)

m = torch.load(f'{D}/mean_cache.pt', map_location='cpu')
s = torch.load(f'{D}/std_cache.pt', map_location='cpu')
model = get_model('mlp', config.device, m.shape[1], 2)
model.load_state_dict(torch.load(f'{D}/weights.pth', map_location='cpu'))
model.to(torch.float).eval()
params = build_extraction_parameters(planted.shape[1])


def margins(images):
    with torch.no_grad():
        logits = model(((generate_features(images, params, False) - m) / s).to(torch.float))
    return (logits[:, 1] - logits[:, 0]).numpy()


with_glyph, without = margins(planted[fatty]), margins(plain[fatty])
records = []
for k, i in enumerate(fatty):
    g, tissue, a = planted[i] == SHORTCUT_VALUE, planted[i] > 0, sal[i]
    t = np.sort(a[tissue])
    records.append(dict(
        test_index=int(i), patient=groups[rows[i]],
        glyph_sum=a[g].sum(), glyph_sum_scaled=a[g].sum() / np.abs(a[tissue]).max(),
        glyph_share_pos=a[g & (a > 0)].sum() / a[tissue & (a > 0)].sum(),
        glyph_pct=(np.searchsorted(t, a[g]) / t.size).mean(),
        margin_with=with_glyph[k], margin_without=without[k],
        margin_drop=with_glyph[k] - without[k], flip=int(with_glyph[k] > 0 and without[k] <= 0)))
df = pd.DataFrame(records)
df.to_csv(f'{D}/glyph_flip.csv', index=False)
print(f'fatty test images {len(df)}; predicted fatty with glyph {int((df.margin_with > 0).sum())};'
      f' flip when removed {int(df.flip.sum())}')
print(df.groupby('flip')[['glyph_sum', 'glyph_sum_scaled', 'glyph_share_pos', 'glyph_pct',
                          'margin_drop']].mean().round(4).to_string())
for col in ('glyph_sum', 'glyph_sum_scaled', 'glyph_share_pos', 'glyph_pct'):
    r, p = stats.pointbiserialr(df.flip, df[col])
    rho, prho = stats.spearmanr(df[col], df.flip)
    rd, pd_ = stats.spearmanr(df[col], df.margin_drop)
    print(f'{col:17s} vs flip: point-biserial r {r:+.3f} (p {p:.3g}), Spearman {rho:+.3f} (p {prho:.3g})'
          f' | vs margin drop: Spearman {rd:+.3f} (p {pd_:.3g})')
print('\nper patient: flips / frames, mean glyph_pct')
print(df.groupby('patient').agg(flips=('flip', 'sum'), frames=('flip', 'size'),
                                glyph_pct=('glyph_pct', 'mean'),
                                margin_drop=('margin_drop', 'mean')).round(3).to_string())
