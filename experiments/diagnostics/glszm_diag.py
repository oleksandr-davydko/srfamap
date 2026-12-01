"""Diagnostic for glszm_unclipped.py: does the snapshot engine itself reproduce the stored test maps?

Same hook pattern as glszm_unclipped.py (copied model, --step saliency, train/dev maps skipped).
Regenerates a few test maps with the unmodified generator.generate_saliency_maps and compares them
with the stored test_saliency_raw.npy; then runs one image twice to test determinism. Writes nothing.

    python -m experiments.diagnostics.glszm_diag <stored test_saliency_raw.npy> <test indices, comma> -- <CLI args, --step saliency>
"""
import os
import runpy
import sys

import numpy as np

from experiments.paths import CLI, REPO

argv = sys.argv[1:]
cut = argv.index('--')
reported_path, idxs = argv[0], [int(i) for i in argv[1].split(',')]
os.chdir(REPO)
from radiomics_saliency.steps import saliency as saliency_step


def study(images, labels, generator, cache_path, description='', **kwargs):
    if not os.path.basename(cache_path).startswith('test_'):
        return None
    from scipy.stats import spearmanr
    stored = np.load(reported_path)
    lab = np.asarray(labels).reshape(-1)
    print('stored shape', stored.shape, 'n test', len(images), 'n_steps kw', kwargs.get('saliency_n_steps'),
          'eg_samples', generator.eg_samples, 'chunk', generator.eg_baseline_chunk, flush=True)
    for i in idxs:
        m = generator.generate_saliency_maps(images[i:i + 1], lab[i:i + 1], n_steps=32, batch_size=1)[0]
        s = stored[i]
        d = np.abs(m - s).max() / (np.abs(s).max() + 1e-12)
        keep = (m != 0) | (s != 0)
        print(f'image {i}: target {lab[i]} engine-vs-stored max rel {d:.3e}, '
              f'spearman {spearmanr(m[keep], s[keep]).correlation:.4f}, '
              f'max|stored| {np.abs(s).max():.3f} max|engine| {np.abs(m).max():.3f}', flush=True)
    i = idxs[0]
    m1 = generator.generate_saliency_maps(images[i:i + 1], lab[i:i + 1], n_steps=32, batch_size=1)[0]
    m2 = generator.generate_saliency_maps(images[i:i + 1], lab[i:i + 1], n_steps=32, batch_size=1)[0]
    print('engine repeat max abs diff', float(np.abs(m1 - m2).max()), flush=True)
    os._exit(0)


saliency_step.generate_and_cache_saliency_maps = study
sys.argv = ['statistical_radiomics_saliency_maps.py'] + argv[cut + 1:]
runpy.run_path(CLI, run_name='__main__')
