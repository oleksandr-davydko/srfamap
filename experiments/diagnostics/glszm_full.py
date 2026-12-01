"""BloodMNIST split 0 retrained on the full GLSZM: do the SRFAMap maps change, and what does it cost?

The reported classifier's GLSZM has 64 zone-size columns (64x64 images), so every zone of 64 px or
more is counted in the last column. Here the base model is retrained with --glszm-max-size 4096
(every zone keeps its true size; same partition, folds, seeds, hyperparameters and logit target)
and SRFAMap maps are built on it for a few test images with the reported recipe (stratified
references, 32 Gauss-Legendre steps, shared attributions). The standard engine back-projects each
zone from its own size column, so no pipeline change is needed; this script only hooks the
saliency step to map a sample instead of the whole split, and records the timing.

    maps:     run the CLI (--step saliency) on a model directory, map --n-images test images
              (np.random.default_rng(--sample-seed), without replacement, sorted), record per
              image the predicted class, wall time and the IG part of it, the completeness, and
              the clipped-zone mask (pixels of zones >= 64 px). With --reported, also the
              reproduction error against the stored maps (run it on the reported model first:
              it checks that the hook reproduces the stored maps on the same GPU and gives the
              reported model's time per image under today's load).
    compare:  reported (stored test_saliency_raw.npy) vs retrained maps on the same images: the
              per-image statistics of glszm_unclipped.region_stats over tissue and over
              clipped-zone pixels, and whether both models predict the same class.

    python -m experiments.diagnostics.glszm_full maps --out DIR --n-images 20 --sample-seed 0 \\
        [--reported test_saliency_raw.npy] -- <CLI args, --step saliency>
    python -m experiments.diagnostics.glszm_full compare --old DIR --new DIR --reported test_saliency_raw.npy --out DIR
    python -m experiments.diagnostics.glszm_full compare --new DIR --old-predictions test_predictions.csv \\
        --reported test_saliency_raw.npy --out DIR
        (no maps run on the reported model: its classes from --step predict, masks from the new run)
"""
import argparse
import csv
import hashlib
import json
import os
import runpy
import sys
import time

import numpy as np

from experiments import paths

REPO = os.environ.get('SRFAMAP_REPO', paths.REPO)   # code to run (default: this checkout)
CLIPPED_WIDTH = 64   # the reported GLSZM width (image width)


def run_maps(args, cli_args):
    sys.path.insert(0, REPO)
    os.chdir(REPO)
    import torch
    from radiomics_saliency.engines import saliency_engine as se
    from radiomics_saliency.feature_extraction import (get_mapping_method, glszm_width,
                                                       prepare_radiomics_rs_attributions, prepare_radiomics_rs_image)
    from radiomics_saliency.steps import saliency as saliency_step

    stash = {}
    original_set_refs = se.SaliencyMapGenerator.set_stratified_references

    def set_refs_and_stash(self, images, labels):
        chosen = original_set_refs(self, images, labels)
        stash['chosen'] = [int(c) for c in chosen]
        return chosen

    se.SaliencyMapGenerator.set_stratified_references = set_refs_and_stash

    def study(images, predicted_labels, generator, cache_path, description='', **kwargs):
        if not os.path.basename(cache_path).startswith('test_'):
            stash.setdefault('n_' + os.path.basename(cache_path).split('_')[0], int(len(images)))
            return None                                   # train/dev maps are not needed
        os.makedirs(args.out, exist_ok=True)
        configs = generator.feature_configs
        gi = [i for i, (m, _) in enumerate(configs) if m == 'glszm']
        assert len(gi) == 1, gi
        gparams = configs[gi[0]][1]
        n_steps = int(kwargs.get('saliency_n_steps', 32))
        batch_size = max(1, int(kwargs.get('saliency_batch_size', 4)))
        assert generator.ig_reference == 'stratified' and generator.share_attributions
        generator.profile_enabled = True

        rng = np.random.default_rng(args.sample_seed)
        n = min(args.n_images, len(images))
        sample = np.sort(rng.choice(len(images), size=n, replace=False))
        targets = np.asarray(predicted_labels).reshape(-1)
        reported = np.load(args.reported, mmap_mode='r') if args.reported else None
        if reported is not None:
            assert reported.shape[0] == len(images), (reported.shape, len(images))

        maps, clipped, tissue, rows = [], [], [], []
        mapper = get_mapping_method('glszm', **gparams)
        last = np.zeros((256, CLIPPED_WIDTH), dtype='float32')
        last[:, -1] = 1
        started = time.perf_counter()
        for pos, idx in enumerate(sample):
            image = images[idx]
            c = int(targets[idx])
            ig_before = generator.profile_stats['integrated_gradients_seconds']
            generator._sync_device()
            t0 = time.perf_counter()
            m = generator.generate_saliency_maps(images[idx:idx + 1], [c], n_steps=n_steps, batch_size=batch_size)
            generator._sync_device()
            seconds = time.perf_counter() - t0
            ig_seconds = generator.profile_stats['integrated_gradients_seconds'] - ig_before
            m = np.asarray(m[0], dtype='float32')
            prepared = prepare_radiomics_rs_image(image)
            # members of zones >= 64 px: the reported (64-column) GLSZM's last column, projected
            cz = mapper(image=prepared, attributions=prepare_radiomics_rs_attributions(last)) > 0
            maps.append(m)
            clipped.append(cz)
            tissue.append(prepared > 0)
            row = {'test_index': int(idx), 'predicted': c,
                   'image_md5': hashlib.md5(np.ascontiguousarray(image).tobytes()).hexdigest(),
                   'seconds': seconds, 'ig_seconds': ig_seconds,
                   'ig_seconds_per_reference': ig_seconds / generator.eg_samples,
                   'n_clipped_px': int(cz.sum()), 'n_tissue': int((prepared > 0).sum())}
            if reported is not None:
                ref_map = np.asarray(reported[idx], dtype='float32')
                diff = float(np.max(np.abs(m - ref_map)))
                row.update(repro_max_abs=diff, repro_max_rel=diff / (float(np.max(np.abs(ref_map))) or 1.0))
            rows.append(row)
            print(f'[{pos + 1}/{n}] image {idx}: class {c}, {seconds:.1f}s (IG {ig_seconds:.1f}s)'
                  + (f', repro {row["repro_max_rel"]:.1e}' if reported is not None else ''), flush=True)
        map_seconds = time.perf_counter() - started

        t0 = time.perf_counter()
        records = generator.compute_completeness(images[sample], targets[sample], n_steps=n_steps)
        completeness_seconds = time.perf_counter() - t0
        for row, rec in zip(rows, records):
            row['completeness_rel'] = float(rec['relative_error'])
            row['completeness_abs'] = float(rec['absolute_error'])

        np.save(f'{args.out}/maps.npy', np.stack(maps))
        np.save(f'{args.out}/clipped_mask.npy', np.stack(clipped))
        np.save(f'{args.out}/tissue_mask.npy', np.stack(tissue))
        with open(f'{args.out}/per_image.csv', 'w', newline='') as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        sec = np.array([r['seconds'] for r in rows])
        ig = np.array([r['ig_seconds_per_reference'] for r in rows])
        meta = {'cli_args': cli_args, 'glszm_width': int(glszm_width()),
                'glszm_params': {k: (int(v) if isinstance(v, (int, np.integer)) else v) for k, v in gparams.items()},
                'n_test': int(len(images)), 'n_train_maps': stash.get('n_train'), 'n_dev_maps': stash.get('n_dev'),
                'sample_seed': int(args.sample_seed), 'sample': [int(i) for i in sample],
                'references_train_positions': stash.get('chosen'), 'n_references': int(generator.eg_samples),
                'n_steps': n_steps, 'saliency_batch_size': batch_size,
                'gpu': torch.cuda.get_device_name(generator.device) if generator.device.type == 'cuda' else 'cpu',
                'map_seconds_total': map_seconds,
                'seconds_per_image': {'median': float(np.median(sec)), 'mean': float(sec.mean()),
                                      'q1': float(np.percentile(sec, 25)), 'q3': float(np.percentile(sec, 75))},
                'ig_seconds_per_reference_median': float(np.median(ig)),
                'completeness_seconds': completeness_seconds,
                'completeness_rel_median': float(np.median([r['completeness_rel'] for r in rows])),
                'repro_max_rel': max(r['repro_max_rel'] for r in rows) if reported is not None else None}
        json.dump(meta, open(f'{args.out}/maps.json', 'w'), indent=1)
        print(f'[done] {n} images in {map_seconds:.0f}s, median {meta["seconds_per_image"]["median"]:.1f}s/image, '
              f'completeness rel median {meta["completeness_rel_median"]:.4f}', flush=True)
        os._exit(0)

    saliency_step.generate_and_cache_saliency_maps = study
    sys.argv = ['statistical_radiomics_saliency_maps.py'] + cli_args
    runpy.run_path(os.path.join(REPO, 'statistical_radiomics_saliency_maps.py'), run_name='__main__')
    raise SystemExit('the CLI ended before reaching the test maps: was --step saliency given?')


def iqr(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if not x.size:
        return {'median': None, 'q1': None, 'q3': None, 'n': 0}
    q1, med, q3 = np.percentile(x, [25, 50, 75])
    return {'median': float(med), 'q1': float(q1), 'q3': float(q3), 'n': int(x.size)}


def compare(args):
    sys.path.insert(0, REPO)
    os.chdir(REPO)
    from experiments.diagnostics.glszm_unclipped import region_stats, STAT_KEYS
    new_meta = json.load(open(f'{args.new}/maps.json'))
    rows_new = list(csv.DictReader(open(f'{args.new}/per_image.csv')))
    if args.old:
        # a maps run on the reported model: same images, its predictions, timing and reproduction check
        old_meta = json.load(open(f'{args.old}/maps.json'))
        assert old_meta['sample'] == new_meta['sample'], 'the two runs mapped different test images'
        rows_old = list(csv.DictReader(open(f'{args.old}/per_image.csv')))
        assert [r['image_md5'] for r in rows_old] == [r['image_md5'] for r in rows_new], 'test images differ'
        assert np.array_equal(np.load(f'{args.old}/clipped_mask.npy'), np.load(f'{args.new}/clipped_mask.npy'))
        predicted_old = [int(r['predicted']) for r in rows_old]
    else:
        # no maps run on the reported model: its per-image test predictions from --step predict
        # (test_predictions.csv, rows in test-set order); the stored maps are the reported ones
        old_meta = None
        preds = list(csv.DictReader(open(args.old_predictions)))
        predicted_old = [int(preds[i]['predicted']) for i in new_meta['sample']]
    reported_all = np.load(args.reported, mmap_mode='r')
    assert reported_all.shape[0] == new_meta['n_test'], (reported_all.shape, new_meta['n_test'])
    new_maps = np.load(f'{args.new}/maps.npy')
    clipped = np.load(f'{args.new}/clipped_mask.npy')   # from the images only: identical in both runs
    tissue = np.load(f'{args.new}/tissue_mask.npy')
    rows = []
    for k, idx in enumerate(new_meta['sample']):
        a = np.asarray(reported_all[idx], dtype='float32')
        b = new_maps[k]
        row = {'test_index': idx, 'predicted_reported': predicted_old[k],
               'predicted_retrained': int(rows_new[k]['predicted'])}
        row['same_class'] = row['predicted_reported'] == row['predicted_retrained']
        for rname, region in (('tissue', tissue[k]), ('clipped', clipped[k] & tissue[k])):
            for key, v in region_stats(a, b, region).items():
                row[f'{rname}_{key}'] = v
        rows.append(row)
    os.makedirs(args.out, exist_ok=True)
    with open(f'{args.out}/compare_per_image.csv', 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    summary = {'definition': __doc__.split('    python')[0].strip(), 'n_images': len(rows),
               'test_indices': new_meta['sample'], 'sample_seed': new_meta['sample_seed'],
               'reported_predictions': 'maps run ' + args.old if args.old else args.old_predictions,
               'same_class': int(sum(r['same_class'] for r in rows)), 'metrics': {}}
    for subset, keep in (('all', lambda r: True), ('same_class', lambda r: r['same_class'])):
        sel = [r for r in rows if keep(r)]
        summary['metrics'][subset] = {f'{rn}_{k}': iqr([r[f'{rn}_{k}'] for r in sel])
                                      for rn in ('tissue', 'clipped') for k in STAT_KEYS}
        summary['metrics'][subset]['n_clipped_px'] = iqr([r['clipped_n_region'] for r in sel])
    timing_keys = ('gpu', 'seconds_per_image', 'ig_seconds_per_reference_median', 'n_references', 'n_steps',
                   'saliency_batch_size', 'glszm_width', 'map_seconds_total', 'completeness_seconds')
    summary['timing'] = {'retrained_model': {k: new_meta.get(k) for k in timing_keys}}
    summary['checks'] = {'completeness_rel_median_retrained': new_meta['completeness_rel_median'],
                         'completeness_rel_retrained': iqr([float(r['completeness_rel']) for r in rows_new]),
                         'references_retrained': new_meta['references_train_positions']}
    if old_meta is not None:
        summary['timing']['reported_model'] = {k: old_meta.get(k) for k in timing_keys}
        summary['checks'].update(reported_repro_max_rel=old_meta['repro_max_rel'],
                                 completeness_rel_median_reported=old_meta['completeness_rel_median'],
                                 references_reported=old_meta['references_train_positions'])
    json.dump(summary, open(f'{args.out}/compare_summary.json', 'w'), indent=1)
    for k in ('tissue_spearman', 'tissue_top10_overlap', 'tissue_top10_chance', 'tissue_sign_agreement',
              'tissue_pos_size_rel_change', 'clipped_spearman', 'clipped_top10_overlap', 'clipped_sign_agreement'):
        o = summary['metrics']['all'][k]
        print(f'{k}: median {o["median"]} IQR [{o["q1"]}, {o["q3"]}] n={o["n"]}')
    print('same class:', summary['same_class'], '/', len(rows), '; timing:', json.dumps(summary['timing']))


def main():
    argv = sys.argv[1:]
    mode, argv = argv[0], argv[1:]
    cli_args = []
    if '--' in argv:
        cut = argv.index('--')
        argv, cli_args = argv[:cut], argv[cut + 1:]
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--reported')
    p.add_argument('--old')
    p.add_argument('--new')
    p.add_argument('--old-predictions', help='compare without --old: test_predictions.csv of the reported model')
    p.add_argument('--n-images', type=int, default=20)
    p.add_argument('--sample-seed', type=int, default=0)
    args = p.parse_args(argv)
    if mode == 'maps':
        run_maps(args, cli_args)
    elif mode == 'compare':
        compare(args)
    else:
        raise SystemExit(f'unknown mode {mode}')


if __name__ == '__main__':
    main()
