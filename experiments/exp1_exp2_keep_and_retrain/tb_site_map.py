"""Recover the origin site (Shenzhen / Montgomery) of every image in the TB arrays.

images.npy / images_only_roi.npy / labels.npy (800 images, 256x256; the two image arrays
share their row order) were prepared without keeping file names, in an order unrelated to
the file names, so the site of each row is recovered by matching it to its source PNG
(CHNCXR_* = Shenzhen, 662; MCUCXR_* = Montgomery, 138). Rows and PNGs are reduced to 64x64
z-scored thumbnails (the PNG opened with convert('L'): going through numpy first mangles the
16-bit PNGs) and assigned one-to-one (Hungarian) by correlation. Checks printed: the TB label
of every row against metadata.csv, and how exact and unambiguous the matches are.

    python -m experiments.exp1_exp2_keep_and_retrain.tb_site_map <dir with images/ and metadata.csv> <prepared dir> <out.csv>

Output: row,file,site,label,findings_label,corr,second_corr
"""
import os
import sys

import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linear_sum_assignment

SRC, PREP, OUT = sys.argv[1:4]
T = 64


def thumb(img):
    a = np.asarray(img.convert('L').resize((T, T), Image.BILINEAR), dtype='float64').ravel()
    return (a - a.mean()) / (a.std() + 1e-9)


meta = pd.read_csv(f'{SRC}/metadata.csv')
files = sorted(os.listdir(f'{SRC}/images'))
src = np.stack([thumb(Image.open(f'{SRC}/images/{f}')) for f in files])
images = np.load(f'{PREP}/images.npy')
labels = np.load(f'{PREP}/labels.npy').astype(int).ravel()
rows = np.stack([thumb(Image.fromarray(im)) for im in images])
corr = rows @ src.T / rows.shape[1]
r, c = linear_sum_assignment(-corr)
best = corr[r, c]
masked = corr.copy()
masked[r, c] = -np.inf
second = masked.max(axis=1)[r]
findings = dict(zip(meta.study_id, meta.findings))
out = pd.DataFrame({'row': r, 'file': [files[j] for j in c],
                    'site': ['Shenzhen' if files[j].startswith('CHNCXR') else 'Montgomery' for j in c],
                    'label': labels[r],
                    'findings_label': [int(findings[files[j]] != 'normal') for j in c],
                    'corr': best, 'second_corr': second})
out.to_csv(OUT, index=False)
print(f'rows {len(out)}; sites {out.site.value_counts().to_dict()}')
print(f'label agreement with metadata.csv: {(out.label == out.findings_label).sum()} of {len(out)}')
print(f'match corr: min {best.min():.4f}, median {np.median(best):.4f}; '
      f'margin over next best: min {(best - second).min():.4f}')
