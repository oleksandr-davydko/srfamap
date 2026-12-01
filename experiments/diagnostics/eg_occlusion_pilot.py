"""Pilot: does averaging the SRFAMap over 8 Expected-Gradients references raise its agreement
with occlusion? One split, the first test images, test maps only, nothing retrained.

For the first --images test images the SRFAMap is generated twice with the trained model:
with eg_samples = 1, the reported setting, and with eg_samples = --samples, which averages
Integrated Gradients over that many pool references (the first of the seeded pool, the ones
of experiments/diagnostics/ig_reference_study.py). The eg_samples = 1 maps must reproduce --cached-saliency
(--min-reproduction-r), which shows this run matches the reported setup. Each set is then
scored against the same occlusion maps with experiments/common/occlusion_agreement.py's patch metrics.

--stratified adds a third setting, <samples> references again but one per class: the
references are training images, for each class the first of a seeded shuffle of the images
with that true label (--samples must equal the number of classes).

--share-attributions adds, for every setting, the same maps with attribution sharing on, as
<setting>_shared. The unshared eg_samples = 1 maps stay, as they are what reproduces the cache.

Writes to --out: eg_maps.npz, eg_occlusion_images.csv (one row per image and setting) and
eg_occlusion_summary.json (means over images, and the map correlation of the two settings).

    python -m experiments.diagnostics.eg_occlusion_pilot --out DIR --occlusion test_occlusion_raw.npy \\
        --cached-saliency test_saliency_raw.npy [--images 20] [--samples 8] [--patch 7] [--stratified] \\
        [--share-attributions] -- <statistical_radiomics_saliency_maps.py arguments with --step saliency>
The model directory given to the CLI should be a scratch copy: --step saliency reads it.
"""
import argparse
import itertools
import json
import math
import os
import runpy
import sys

import numpy as np

from experiments.paths import CLI, REPO
from experiments.common.occlusion_agreement import METRICS, correlation, image_metrics, patch_tables, write_csv
from radiomics_saliency.engines.saliency_engine import stratified_indices


def score(occlusion, maps, patch, name):
    """One row per image: the patch metrics of ``maps`` against ``occlusion``."""
    drop, attribution, tissue_px, _ = patch_tables(occlusion, maps, patch, patch)
    n = len(drop)
    return [{'setting': name, 'image': i,
             **image_metrics(drop[i], attribution[i], tissue_px[i], patch, drop[(i + 1) % n] if n > 1 else None)}
            for i in range(n)]


def means(rows):
    """Mean and sd over images of each metric, per setting."""
    out = {}
    for name in sorted({r['setting'] for r in rows}):
        out[name] = {}
        for m in METRICS:
            values = np.array([r[m] for r in rows if r['setting'] == name], dtype='float64')
            values = values[~np.isnan(values)]
            out[name][m] = {'mean': float(values.mean()) if len(values) else math.nan,
                            'sd': float(values.std(ddof=1)) if len(values) > 1 else math.nan, 'n': int(len(values))}
    return out


def paired_pearson(rows, a, b):
    """Per image pearson of setting b minus that of a: mean, sd, images improved, n."""
    first = {r['image']: r['pearson'] for r in rows if r['setting'] == a}
    second = {r['image']: r['pearson'] for r in rows if r['setting'] == b}
    d = np.array([second[i] - first[i] for i in first if not math.isnan(second[i] - first[i])])
    return {'mean': float(d.mean()), 'sd': float(d.std(ddof=1)) if len(d) > 1 else math.nan,
            'improved': int((d > 0).sum()), 'n': int(len(d))}


def main():
    argv = sys.argv[1:]
    if '--' not in argv:
        raise SystemExit('usage: eg_occlusion_pilot.py --out DIR --occlusion F --cached-saliency F [...] -- <CLI arguments>')
    cut = argv.index('--')
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--occlusion', required=True)
    parser.add_argument('--cached-saliency', required=True)
    parser.add_argument('--images', type=int, default=20)
    parser.add_argument('--samples', type=int, default=8)
    parser.add_argument('--patch', type=int, default=7)
    parser.add_argument('--min-reproduction-r', type=float, default=0.99)
    parser.add_argument('--stratified', action='store_true')
    parser.add_argument('--share-attributions', action='store_true')
    args = parser.parse_args(argv[:cut])
    os.makedirs(args.out, exist_ok=True)

    os.chdir(REPO)
    import torch
    from radiomics_saliency.feature_extraction import get_texture_matrices
    from radiomics_saliency.pipeline import driver
    from radiomics_saliency.steps import saliency as saliency_step

    train = {}
    run_single_step = driver.run_single_step

    def capture_training_set(step_name, images, labels, indices_train, *rest, **kwargs):
        train.update(images=images[indices_train], labels=np.asarray(labels)[indices_train])
        return run_single_step(step_name, images, labels, indices_train, *rest, **kwargs)

    driver.run_single_step = capture_training_set

    def study(images, predicted_labels, generator, cache_path, description='', **kwargs):
        if not os.path.basename(cache_path).startswith('test_'):
            return None                                   # train/dev maps are not needed
        n = args.images
        images, labels = images[:n], np.asarray(predicted_labels).reshape(-1)[:n]
        n_steps = int(kwargs.get('saliency_n_steps', 32))
        batch = max(1, int(kwargs.get('saliency_batch_size', 4)))
        maps = {}

        def generate(name):
            for suffix, shared in [('', False)] + [('_shared', True)] * args.share_attributions:
                generator.share_attributions = shared
                print(f'[{name}{suffix}] {n} test maps, {n_steps} steps', flush=True)
                maps[name + suffix] = generator.generate_saliency_maps(images, labels, n_steps=n_steps, batch_size=batch)

        for samples in (1, args.samples):
            generator.eg_samples = samples
            generate(f'eg{samples}')
        strata = None
        if args.stratified:
            chosen = stratified_indices(train['labels'])
            if len(chosen) != args.samples:
                raise SystemExit(f'{len(chosen)} classes for {args.samples} references')
            strata = {'train_positions': chosen, 'classes': np.unique(train['labels']).tolist()}
            matrices = [get_texture_matrices(train['images'][i], generator.feature_configs) for i in chosen]
            generator.baseline_pool = generator.vectorizer.transform_batch(matrices).to(torch.float).to(generator.device)
            print(f'[stratified] {args.samples} references, one per class: {chosen}', flush=True)
            generate(f'eg{args.samples}_stratified')
        cached = np.load(args.cached_saliency)[:n]
        reproduction_r = float(np.corrcoef(maps['eg1'].ravel(), cached.ravel())[0, 1])
        print(f'[check] eg_samples 1 against the cached maps: r = {reproduction_r:.6f}', flush=True)
        if not reproduction_r >= args.min_reproduction_r:
            raise SystemExit(f'the cached maps were not reproduced (r = {reproduction_r:.4f}): results not valid')
        occlusion = np.load(args.occlusion)[:n]
        rows = [r for setting in maps for r in score(occlusion, maps[setting], args.patch, setting)]
        np.savez_compressed(f'{args.out}/eg_maps.npz', predicted=labels, **maps)
        write_csv(f'{args.out}/eg_occlusion_images.csv', rows)
        def between(a, b):
            values = [correlation(maps[a][i].ravel().astype('float64'), maps[b][i].ravel().astype('float64'))
                      for i in range(n)]
            return {'mean': float(np.nanmean(values)), 'min': float(np.nanmin(values))}

        result = {'images': n, 'samples': args.samples, 'n_steps': n_steps, 'attribution_mode': generator.attribution_mode,
                  'reproduction_r': reproduction_r, 'patch': args.patch, 'metrics': means(rows),
                  'strata': strata,
                  'pearson_change': {s: paired_pearson(rows, 'eg1', s) for s in maps if s != 'eg1'},
                  'map_correlation_between_settings': {f'{a} vs {b}': between(a, b)
                                                       for a, b in itertools.combinations(maps, 2)}}
        with open(f'{args.out}/eg_occlusion_summary.json', 'w') as f:
            json.dump(result, f, indent=1)
        print(json.dumps(result, indent=1), flush=True)
        os._exit(0)

    saliency_step.generate_and_cache_saliency_maps = study
    sys.argv = ['statistical_radiomics_saliency_maps.py'] + argv[cut + 1:]
    runpy.run_path(CLI, run_name='__main__')
    raise SystemExit('the CLI ended before reaching the test maps: was --step saliency given?')


if __name__ == '__main__':
    main()
