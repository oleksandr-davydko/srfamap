"""Build a tree's RFAM map store (engines/rfam_store.py): each (image, feature) map the 20
splits pick, once.

The work list is the rank pilot's per-split rankings (ranks_<tree>_<split>.csv, columns
<selection>_s<steps>, computed by the pipeline's own --step rfam path with
config.activation_ig_steps); the features are spread over ``--workers`` processes, each
writing whole feature files, so workers never write the same file. A split's RFAM step with
--rfam-store re-ranks its images itself and builds any map the store still lacks, so the
work list only has to be nearly complete, not exact.

The images and the map generator come from the pipeline itself: the script runs
statistical_radiomics_saliency_maps.py --step rfam for one split of the entry (whose loaded
train/dev pool and test set together hold every image of the dataset) with the rfam step
replaced by the builder, so the images are loaded, subsampled and quantised exactly as the
splits see them and hash to the same keys.

usage: python -m experiments.common.build_rfam_store --config experiments/common/pipeline_thesis.json --entry NAME
           --ranks DIR [--selections 1,2,3] [--worker K --workers N] [-d GPU] [--split S]
"""
import argparse
import glob
import json
import os
import runpy
import shlex
import sys
import time

from experiments.common.pipeline import expand
from experiments.paths import CLI, REPO


def parse():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--entry', required=True)
    p.add_argument('--ranks', required=True, help='directory of ranks_<tree>_<split>.csv')
    p.add_argument('--selections', default='1,2,3')
    p.add_argument('--worker', type=int, default=0)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('-d', '--device', type=int, default=0)
    p.add_argument('--split', type=int, default=0, help='split whose loaded images serve as the image source')
    return p.parse_args()


def work_list(ranks_dir, tree, selections, steps):
    """{feature index: set of image keys} over every split's rankings."""
    import pandas as pd
    files = sorted(glob.glob(os.path.join(ranks_dir, f'ranks_{tree}_*.csv')))
    if not files:
        raise FileNotFoundError(f'no ranks_{tree}_*.csv in {ranks_dir}')
    work = {}
    for f in files:
        t = pd.read_csv(f)
        for s in selections:
            for key, index in zip(t['image'], t[f'{s}_s{steps}']):
                work.setdefault(int(index), set()).add(key)
    return work, len(files)


def assign(work, worker, workers):
    """Features of this worker: largest first, each to the least loaded worker."""
    load = [0] * workers
    mine = []
    for index in sorted(work, key=lambda i: (-len(work[i]), i)):
        w = load.index(min(load))
        load[w] += len(work[index])
        if w == worker:
            mine.append(index)
    return mine


def main():
    args = parse()
    cfg = json.load(open(args.config))
    entry = next(d for d in cfg['datasets'] if d['name'] == args.entry)
    tree = entry.get('tree', entry['name'])
    selections = [s if s in ('neg', 'zero') else int(s) for s in args.selections.split(',')]

    os.chdir(REPO)
    import numpy as np

    from radiomics_saliency import config
    from radiomics_saliency.engines import rfam_engine, rfam_store
    from radiomics_saliency.pipeline import router

    def build(images_train, images_dev, images_test, medians, saliency_map_generator, model_path, **kwargs):
        rfam_store.check_variant()
        work, n_splits = work_list(args.ranks, tree, selections, config.activation_ig_steps)
        mine = assign(work, args.worker, args.workers)
        directory = rfam_store.store_dir(model_path, rfam_engine.rfam_variant())
        images = {}
        for batch in (images_train, images_dev, images_test):
            for image in batch:
                images[rfam_store.image_key(image)] = image
        needed = set().union(*(work[i] for i in mine)) if mine else set()
        lost = needed - set(images)
        if lost:
            raise RuntimeError(f'{len(lost)} of {len(needed)} images of the work list are not among the '
                               f'{len(images)} images split {args.split} loads')
        total = sum(len(work[i]) for i in mine)
        print(f'{tree}: {n_splits} splits ranked, {len(work)} features, {sum(map(len, work.values()))} maps; '
              f'worker {args.worker}/{args.workers}: {len(mine)} features, {total} maps -> {directory}', flush=True)
        done, started = 0, time.time()
        for index in mine:
            keys = sorted(work[index])
            keys_path = rfam_store.feature_path(directory, index)[:-len('.npy')] + '_keys.json'
            if os.path.exists(keys_path) and set(json.load(open(keys_path))) >= set(keys):
                done += len(keys)
                continue
            maps = [rfam_engine.store_map(saliency_map_generator, images[k], index, medians) for k in keys]
            rfam_store.write_feature(directory, index, keys, maps)
            done += len(keys)
            rate = done / max(time.time() - started, 1e-9)
            print(f'feature {index}: {len(keys)} maps; {done}/{total} done, {rate:.2f} maps/s, '
                  f'~{(total - done) / max(rate, 1e-9) / 3600:.1f} h left', flush=True)
        print('worker finished', flush=True)
        return {}

    router.STEP_REGISTRY['rfam'] = build
    variant = entry['variants'][0]['args']
    sys.argv = ['statistical_radiomics_saliency_maps.py', '-b', str(args.split), '-e', str(args.split + 1),
                '-d', str(args.device), '-dt', expand(cfg['data']), '-dn', entry['dn'],
                '-r', os.path.join(expand(entry['out']), tree), '-m', 'mlp', '--hidden-size', '128', '--hidden-layers', '4',
                '--batch-size', '60', '--saliency-batch-size', '1', '--step', 'rfam'] + \
        shlex.split(cfg.get('common_args', '')) + shlex.split(entry.get('extra', '')) + shlex.split(variant)
    runpy.run_path(CLI, run_name='__main__')


if __name__ == '__main__':
    main()
