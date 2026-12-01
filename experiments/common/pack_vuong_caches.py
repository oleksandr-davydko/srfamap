"""Rewrite a tree's Vuong RFAM rank caches as packed bits (rfam_engine.pack_binary).

Vuong maps are binary, so a split's caches need one bit per pixel. This converts the caches
written before that (float32 arrays, or references into the tree's rfam_store with per-row
thresholds) in place: each is loaded exactly as a run loads it (rfam_engine.load_rank_cache),
packed, checked to unpack to the same maps, and written through the same temporary-and-rename
path as the pipeline, so a run reading it meanwhile sees the old or the new file, never half
of one. Caches already packed are skipped. Nothing is deleted: the tree's store, once no cache
references it, is removed by hand.

usage: python -m experiments.common.pack_vuong_caches TREE_DIR [TREE_DIR ...] [--tag vuong_p7] [--dry-run]
"""
import argparse
import glob
import json
import os

import numpy as np

import experiments.paths  # noqa: F401  (puts the repository on sys.path)
from radiomics_saliency import config
from radiomics_saliency.engines import rfam_engine


def caches(tree, tag):
    return sorted(p for p in glob.glob(os.path.join(tree, '*', 'maps', f'*_activation_*_{tag}_binary.npy')))


def convert(path, dry_run=False):
    """'packed' / 'skipped' / 'would pack'; raises if the cache is not binary."""
    meta_path = rfam_engine.rank_meta_path(path)
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    if meta.get('format') == 'packbits':
        return 'skipped', 0, 0
    config.activation_ig_steps = meta.get('activation_ig_steps', rfam_engine.LEGACY_IG_STEPS)
    maps = rfam_engine.load_rank_cache(path)
    packed = rfam_engine.pack_binary(maps)
    if packed is None:
        raise ValueError(f'{path}: maps are not binary')
    if not np.array_equal(rfam_engine.unpack_binary(packed, maps.shape), maps):
        raise RuntimeError(f'{path}: packed maps do not unpack to the cached ones')
    before = os.path.getsize(path)
    if dry_run:
        return 'would pack', before, packed.nbytes
    new_meta = {'activation_ig_steps': config.activation_ig_steps, 'format': 'packbits',
                'shape': list(maps.shape), 'packed_from': meta.get('format', 'float32')}
    rfam_engine._write_rank_cache(path, packed, new_meta)
    return 'packed', before, os.path.getsize(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('trees', nargs='+')
    p.add_argument('--tag', default='vuong_p7')
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    for tree in args.trees:
        counts, before, after = {}, 0, 0
        for path in caches(tree, args.tag):
            what, b, a = convert(path, args.dry_run)
            counts[what] = counts.get(what, 0) + 1
            before, after = before + b, after + a
        print(f'{tree}: {counts}; {before / 1e6:.1f} MB -> {after / 1e6:.1f} MB', flush=True)


if __name__ == '__main__':
    main()
