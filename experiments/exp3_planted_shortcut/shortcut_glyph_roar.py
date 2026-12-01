"""Glyph-only ROAR control for the shortcut datasets (2026-11-14).

Runs the CLI's ROAR step unchanged except for which pixels are removed: every pixel equal to
SHORTCUT_VALUE (the planted glyph; no tissue pixel reaches it) is set to 0, and nothing else,
in train, dev and test. The model is then retrained as in ordinary ROAR, into
<split dir>/retrained_glyph_only. The attribution map is not used for the selection.

Asks: once the glyph itself is gone and no attribution-shaped pattern is cut out, does the
retrained model still reach MCC 1? If not, the ROAR postop MCC 1.000 at 10% and 100% came
from the removal pattern, not from glyph pixels left behind.

    python -m experiments.exp3_planted_shortcut.shortcut_glyph_roar <CLI arguments of a ROAR postop run, without --roar-invert>
"""
import os
import runpy
import sys

import numpy as np

from experiments.paths import CLI, REPO
from data.datasets import SHORTCUT_VALUE

SUBDIR = 'retrained_glyph_only'


def main():
    argv = sys.argv[1:]
    if '--roar-invert' in argv or '--roar-only' not in argv:
        raise SystemExit('usage: shortcut_glyph_roar.py <ROAR CLI arguments with --roar-only, no --roar-invert>')
    os.chdir(REPO)
    from radiomics_saliency.steps import roar_kar_core

    removed = []

    def glyph_mask(images, saliency_maps, percentile=90, sign='postop', invert=False, seed=0, priors=None):
        if invert:
            raise RuntimeError('glyph-only control is ROAR only')
        mask = (np.asarray(images) == SHORTCUT_VALUE).astype('uint8')
        removed.append(int(mask.sum()))
        return mask

    def glyph_dir(model_path, *args, **kwargs):
        return f'{model_path}/{SUBDIR}'

    roar_kar_core.build_high_saliency_exclusion_masks = glyph_mask
    roar_kar_core.output_dir = glyph_dir
    sys.argv = ['statistical_radiomics_saliency_maps.py'] + argv
    runpy.run_path(CLI, run_name='__main__')
    print(f'[glyph-only] pixels removed per call (train, dev, test): {removed}', flush=True)
    if len(removed) != 3:
        raise SystemExit('the ROAR mask builder was not called three times: was this a ROAR run?')


if __name__ == '__main__':
    main()
