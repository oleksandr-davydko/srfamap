"""Test-set SRFAMaps with --share-attributions, written apart from the reported maps.

Uses the trained model of a split. First the first --check-images maps are regenerated with
sharing off and must reproduce the cached test map (--min-reproduction-r), so a difference
found later comes from the sharing alone; then the test maps are generated with it on. Only
<out>/results_<dataset>/<tree>/<split>/maps/test_saliency_raw.npy and its meta are written, the
layout experiments/common/occlusion_agreement.py reads as --saliency-root.

--set train or dev writes that set's maps beside the test map instead, which a KAR run needs.
The check above is not repeated, the reported train and dev maps are pruned; the split's checked
test map must exist under --out and have the same references.

--stratified averages the shared maps over one reference per class, the training images
saliency_engine.stratified_indices picks; the check above stays on the reported single
reference. The references are recorded in the meta.

    python -m experiments.common.shared_test_maps --out DIR [--images 0] [--stratified] [--set test] --
        <statistical_radiomics_saliency_maps.py arguments with --step saliency>
--images 0 = all images of the set.
"""
import argparse
import json
import os
import runpy
import sys

import numpy as np
from tqdm import tqdm

from experiments.paths import CLI, REPO
from radiomics_saliency.engines.saliency_engine import stratified_indices


def output_path(out, cache_path):
    """<out>/results_x/<tree>/<split>/maps/test_saliency_raw.npy for a cache of that tree and split."""
    parts = os.path.normpath(cache_path).split(os.sep)
    return os.path.join(out, *parts[-5:])


def use_stratified_references(generator, images, labels):
    """Replace the generator's references by one training image per class; returns their positions."""
    import torch
    from radiomics_saliency.feature_extraction import get_texture_matrices
    chosen = stratified_indices(labels)
    matrices = [get_texture_matrices(images[i], generator.feature_configs) for i in chosen]
    generator.baseline_pool = generator.vectorizer.transform_batch(matrices).to(torch.float).to(generator.device)
    generator.eg_samples = len(chosen)
    return chosen


def generate_with_progress(generator, images, labels, n_steps, batch, description):
    """The batches of one generate_saliency_maps call, with a progress bar that writes about once a minute."""
    return np.concatenate([
        generator.generate_saliency_maps(images[i:i + batch], labels[i:i + batch], n_steps=n_steps, batch_size=batch)
        for i in tqdm(range(0, len(images), batch), desc=description, mininterval=60)], axis=0)


def check_same_references(path, references):
    """Refuse a train or dev map whose references differ from those of the split's checked test map."""
    with open(os.path.join(os.path.dirname(path), 'test_saliency_raw_meta.json')) as f:
        expected = json.load(f).get('stratified_references')
    found = references.get('stratified_references')
    if found != expected:
        raise SystemExit(f'references {found} differ from the test map\'s {expected}: nothing written')


def main():
    argv = sys.argv[1:]
    if '--' not in argv:
        raise SystemExit('usage: shared_test_maps.py --out DIR [--images N] -- <CLI arguments>')
    cut = argv.index('--')
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--images', type=int, default=0)
    parser.add_argument('--check-images', type=int, default=8)
    parser.add_argument('--min-reproduction-r', type=float, default=0.99)
    parser.add_argument('--stratified', action='store_true')
    parser.add_argument('--set', choices=('test', 'train', 'dev'), default='test')
    args = parser.parse_args(argv[:cut])

    os.chdir(REPO)
    from radiomics_saliency.engines.saliency_engine import check_saliency_cache, saliency_settings
    from radiomics_saliency.pipeline import driver
    from radiomics_saliency.steps import saliency as saliency_step

    train = {}
    run_single_step = driver.run_single_step

    def capture_training_set(step_name, images, labels, indices_train, *rest, **kwargs):
        train.update(images=images[indices_train], labels=np.asarray(labels)[indices_train])
        return run_single_step(step_name, images, labels, indices_train, *rest, **kwargs)

    driver.run_single_step = capture_training_set

    def study(images, predicted_labels, generator, cache_path, description='', **kwargs):
        if not os.path.basename(cache_path).startswith(f'{args.set}_'):
            return None
        n = args.images or len(images)
        n_steps = int(kwargs.get('saliency_n_steps', 32))
        batch = max(1, int(kwargs.get('saliency_batch_size', 4)))
        images, labels = images[:n], np.asarray(predicted_labels).reshape(-1)[:n]
        offset = getattr(generator, 'eg_baseline_offset', 0)
        path = output_path(args.out, cache_path)
        check = {}
        if args.set == 'test':
            check_saliency_cache(cache_path, saliency_settings(n_steps, generator.attribution_mode, generator.eg_samples, offset))
            generator.share_attributions = False
            k = min(args.check_images, n)
            again = generator.generate_saliency_maps(images[:k], labels[:k], n_steps=n_steps, batch_size=batch)
            reproduction_r = float(np.corrcoef(again.ravel(), np.load(cache_path)[:k].ravel())[0, 1])
            print(f'[check] {k} maps with sharing off against the cache: r = {reproduction_r:.6f}', flush=True)
            if not reproduction_r >= args.min_reproduction_r:
                raise SystemExit(f'the cached maps were not reproduced (r = {reproduction_r:.4f}): nothing written')
            check = {'reproduction_r': reproduction_r, 'check_images': k}

        references = {}
        if args.stratified:
            references = {'stratified_references': use_stratified_references(generator, train['images'], train['labels'])}
            print(f'[stratified] references {references["stratified_references"]}', flush=True)
        if args.set != 'test':
            check_same_references(path, references)
        generator.share_attributions = True
        maps = generate_with_progress(generator, images, labels, n_steps, batch, f'{args.set} maps')
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.save(path, maps)
        with open(os.path.splitext(path)[0] + '_meta.json', 'w') as f:
            json.dump({**saliency_settings(n_steps, generator.attribution_mode, generator.eg_samples, offset, True),
                       **check, 'images': int(n), **references}, f, indent=2)
        print(f'wrote {path}', flush=True)
        os._exit(0)

    saliency_step.generate_and_cache_saliency_maps = study
    sys.argv = ['statistical_radiomics_saliency_maps.py'] + argv[cut + 1:]
    runpy.run_path(CLI, run_name='__main__')
    raise SystemExit(f'the CLI ended before reaching the {args.set} maps: was --step saliency given?')


if __name__ == '__main__':
    main()
