"""Where do the SRFAMap test maps of a liver_masked shortcut model (split 0) put the planted
glyph? Per true class, over the images that carry a glyph (value 233; nothing else reaches it):
share of glyph pixels with positive attribution (vs tissue), mean attribution / max|att| on the
glyph, the rest of its box, a 3-px ring around the box and the tissue, the glyph's percentile
among tissue pixels, and the share of glyph pixels inside the ROAR top-10% postop mask
(retrained_postop_p10/test_exclusion_masks.npy) and left in its modified test images.

    python -m experiments.exp3_planted_shortcut.shortcut_glyph_attribution liver_masked_shortcut16fatty1
"""
import os, sys
import numpy as np
from scipy import ndimage

from experiments import paths
from data.datasets import load_dataset_with_heldout_test, SHORTCUT_VALUE

entry = sys.argv[1]
dn = 'liver_fatty_' + entry.removeprefix('liver_')
R = os.environ.get('SHORTCUT_RESULTS', os.path.join(paths.RESULTS, f'results_{entry}', entry, '0'))
DATA = os.environ.get('SHORTCUT_DATA', paths.DATA)
SPLIT = int(os.environ.get('SHORTCUT_SPLIT', 0))
_, _, te, y, _, _ = load_dataset_with_heldout_test(dn, DATA, SPLIT)
y = np.asarray(y).ravel()
sal = np.load(f'{R}/maps/test_saliency_raw.npy').astype(np.float64)
roar = f'{R}/retrained_postop_p10'
removed = np.load(f'{roar}/test_exclusion_masks.npy').reshape(te.shape).astype(bool)
modified = np.load(f'{roar}/modified_test_images.npy').reshape(te.shape)

rows = {0: [], 1: []}
for i in range(len(te)):
    g = te[i] == SHORTCUT_VALUE
    if not g.any():
        continue
    tissue = te[i] > 0
    (r0, c0), (r1, c1) = np.argwhere(g).min(0), np.argwhere(g).max(0) + 1
    box = np.zeros_like(g)
    box[r0:r1, c0:c1] = True
    ring = ndimage.binary_dilation(box, np.ones((7, 7))) & ~box & tissue
    a, scale = sal[i], np.abs(sal[i][tissue]).max()
    rows[y[i]].append(dict(
        g_pos=(a[g] > 0).mean(), tissue_pos=(a[tissue] > 0).mean(),
        g_mean=a[g].mean() / scale, win_mean=a[box & ~g].mean() / scale,
        ring_mean=a[ring].mean() / scale, tissue_mean=a[tissue].mean() / scale,
        g_pct=(a[tissue][None, :] < a[g][:, None]).mean(),
        g_removed=(removed[i] & g).mean() / g.mean(),
        g_left=int((modified[i] == SHORTCUT_VALUE).sum()), g_px=int(g.sum()),
        glyph_share_of_removed=(removed[i] & g).sum() / max(removed[i].sum(), 1)))
for c in (0, 1):
    n_class = int((y == c).sum())
    if not rows[c]:
        print(f'\nclass {c}: no glyph on any of its {n_class} test images')
        continue
    d = {k: np.array([r[k] for r in rows[c]]) for k in rows[c][0]}
    print(f'\nclass {c}: {len(rows[c])} of {n_class} test images carry a glyph ({d["g_px"][0]} px)')
    print(f'  positive attribution: glyph px {d["g_pos"].mean():.3f} (images >50%: {np.sum(d["g_pos"] > .5)})'
          f'  tissue px {d["tissue_pos"].mean():.3f}')
    print(f'  mean attribution / max|att|: glyph {d["g_mean"].mean():+.4f}  box non-glyph {d["win_mean"].mean():+.4f}'
          f'  ring {d["ring_mean"].mean():+.4f}  tissue {d["tissue_mean"].mean():+.4f}')
    print(f'  glyph percentile among tissue: {d["g_pct"].mean():.3f}')
    print(f'  ROAR top-10% postop: glyph share removed {d["g_removed"].mean():.3f}'
          f' (images >=90%: {np.sum(d["g_removed"] >= .9)}, 0%: {np.sum(d["g_removed"] == 0)});'
          f' glyph px left {d["g_left"].mean():.1f}/{d["g_px"][0]}; glyph share of removed px'
          f' {d["glyph_share_of_removed"].mean():.3f}')
