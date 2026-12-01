"""SRFAMaps of a trained shortcut model under another IG reference, for run_shortcut_local.py.

Wraps the CLI's --step saliency, as shared_test_maps.py does: the train, dev and test maps are
made as usual and written to the model directory, but from these references instead of the
first pool image. KAR and ROAR then read them unchanged. The reference goes in each map's meta
as "ig_reference".

  stratified  one training image per class, averaged (eg_samples 2): the images
              shared_test_maps.use_stratified_references picks
  noise       one Gaussian noise image over the whole frame: mean and std of the training
              tissue, rounded, clipped to 1-255 so no pixel is background

    python -m experiments.exp3_planted_shortcut.shortcut_reference_maps --reference noise -- <CLI arguments with --step saliency>
"""
import argparse
import json
import os
import runpy
import sys

import numpy as np

from experiments.paths import CLI, REPO
from data.datasets import SHORTCUT_VALUE
from experiments.common.shared_test_maps import use_stratified_references


def noise_image(images, seed=0):
    """One noise image shaped like ``images[0]``; returns it with the tissue mean and std used."""
    tissue = images[(images > 0) & (images != SHORTCUT_VALUE)].astype(np.float64)
    mean, std = float(tissue.mean()), float(tissue.std())
    noise = np.random.default_rng(seed).normal(mean, std, images.shape[1:])
    return np.clip(np.rint(noise), 1, 255).astype(images.dtype), mean, std


def use_noise_reference(generator, images, seed=0):
    """Make one noise image the generator's only reference; returns what to record in the meta."""
    import torch
    from radiomics_saliency.feature_extraction import get_texture_matrices
    image, mean, std = noise_image(images, seed)
    matrices = [get_texture_matrices(image, generator.feature_configs)]
    generator.baseline_pool = generator.vectorizer.transform_batch(matrices).to(torch.float).to(generator.device)
    generator.eg_samples = 1
    return {'kind': 'noise', 'seed': seed, 'mean': mean, 'std': std}


def main():
    argv = sys.argv[1:]
    if '--' not in argv:
        raise SystemExit('usage: shortcut_reference_maps.py --reference KIND -- <CLI arguments>')
    cut = argv.index('--')
    parser = argparse.ArgumentParser()
    parser.add_argument('--reference', choices=('stratified', 'noise'), required=True)
    args = parser.parse_args(argv[:cut])

    os.chdir(REPO)
    from radiomics_saliency.engines.saliency_engine import saliency_meta_path
    from radiomics_saliency.pipeline import driver
    from radiomics_saliency.steps import saliency as saliency_step

    train, reference = {}, {}
    run_single_step = driver.run_single_step
    generate_and_cache = saliency_step.generate_and_cache_saliency_maps

    def capture_training_set(step_name, images, labels, indices_train, *rest, **kwargs):
        train.update(images=images[indices_train], labels=np.asarray(labels).reshape(-1)[indices_train])
        return run_single_step(step_name, images, labels, indices_train, *rest, **kwargs)

    def with_reference(images, predicted_labels, generator, cache_path, *rest, **kwargs):
        if not reference:
            if args.reference == 'noise':
                reference.update(use_noise_reference(generator, train['images']))
            else:
                chosen = use_stratified_references(generator, train['images'], train['labels'])
                reference.update(kind='stratified', train_positions=chosen,
                                 labels=[int(train['labels'][i]) for i in chosen])
            print(f'[reference] {reference}', flush=True)
        maps = generate_and_cache(images, predicted_labels, generator, cache_path, *rest, **kwargs)
        meta_path = saliency_meta_path(cache_path)
        with open(meta_path) as f:
            meta = json.load(f)
        with open(meta_path, 'w') as f:
            json.dump({**meta, 'ig_reference': reference}, f, indent=2)
        return maps

    driver.run_single_step = capture_training_set
    saliency_step.generate_and_cache_saliency_maps = with_reference
    sys.argv = ['statistical_radiomics_saliency_maps.py'] + argv[cut + 1:]
    runpy.run_path(CLI, run_name='__main__')
    if not reference:
        raise SystemExit('no map was made: was --step saliency given?')


if __name__ == '__main__':
    main()
