"""--eg-baseline-offset, the pipeline key "rfam": false and scripts/seed_model_tree.py
(IG-reference KAR study, review weakness 4, 2026-10-28)."""
import importlib.util
import json
import os
from types import SimpleNamespace

import pytest
import torch

from radiomics_saliency.engines import saliency_engine
from radiomics_saliency.engines.saliency_engine import SaliencyMapGenerator, saliency_settings

ROOT = os.path.join(os.path.dirname(__file__), '..')


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, 'scripts', f'{name}.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_offset_is_recorded_only_when_not_zero():
    assert 'eg_baseline_offset' not in saliency_settings(32, 'logit', 1)
    assert 'eg_baseline_offset' not in saliency_settings(32, 'logit', 1, 0)
    assert saliency_settings(32, 'logit', 1, 3)['eg_baseline_offset'] == 3


def test_a_cache_made_at_another_offset_is_refused(tmp_path):
    cache = tmp_path / 'test_saliency_raw.npy'
    cache.write_bytes(b'')
    meta = saliency_engine.saliency_meta_path(str(cache))
    json.dump(saliency_settings(32, 'logit', 1, 3), open(meta, 'w'))
    saliency_engine.check_saliency_cache(str(cache), saliency_settings(32, 'logit', 1, 3))
    for other in (0, 5):
        with pytest.raises(RuntimeError):
            saliency_engine.check_saliency_cache(str(cache), saliency_settings(32, 'logit', 1, other))
    # and an offset-0 cache (no key) is refused for offset 3
    json.dump(saliency_settings(32, 'logit', 1), open(meta, 'w'))
    with pytest.raises(RuntimeError):
        saliency_engine.check_saliency_cache(str(cache), saliency_settings(32, 'logit', 1, 3))


def test_baseline_indices_start_at_the_offset_and_stay_in_the_pool():
    gen = SimpleNamespace(baseline_pool=torch.zeros(8, 2), eg_baseline_offset=3)
    assert SaliencyMapGenerator._sample_baseline_indices(gen, 1).tolist() == [3]
    assert SaliencyMapGenerator._sample_baseline_indices(gen, 2).tolist() == [3, 4]
    gen.eg_baseline_offset = 0
    assert SaliencyMapGenerator._sample_baseline_indices(gen, 1).tolist() == [0]
    gen.eg_baseline_offset = 7
    with pytest.raises(ValueError):
        SaliencyMapGenerator._sample_baseline_indices(gen, 2)


def test_rfam_false_builds_only_srfamap_jobs(tmp_path):
    pipeline = load('pipeline')
    ds = {'name': 'x_ref3', 'dn': 'x', 'out': str(tmp_path), 'stages': ['main'], 'splits': [0],
          'rfam': False, 'metrics': False, 'sal_directions': ['KAR'],
          'sal_strategies': ['postop', 'random-control', 'least-attributed'],
          'variants': [{'tag': 'rs_bw1_r3', 'args': '--activation-bin-width 1'}]}
    jobs = pipeline.build_jobs(ds, {})
    assert [j.kind for j in jobs].count('base') == 1
    assert not any(j.kind in ('maps', 'metrics') or '_rfam' in j.name for j in jobs)
    assert sorted(j.name for j in jobs if j.kind == 'cond') == sorted(
        f'keep_{s}_p{p}' for s in ('postop', 'random-control', 'least-attributed') for p in pipeline.SHARES)
    # the default still builds the RFAM arm
    assert any(j.kind == 'maps' for j in pipeline.build_jobs(dict(ds, rfam=True), {}))


def test_rfam_directions_kar_drops_every_roar_condition(tmp_path):
    pipeline = load('pipeline')
    ds = {'name': 'x_gl64', 'dn': 'x', 'out': str(tmp_path), 'stages': ['main'], 'splits': [0],
          'sal_directions': ['KAR'], 'rfam_directions': ['KAR'],
          'variants': [{'tag': 'rs_bw1_r3', 'args': '--activation-bin-width 1'}]}
    names = [j.name for j in pipeline.build_jobs(ds, {}) if j.kind == 'cond']
    assert names and not any(n.startswith('retrained_') for n in names)
    assert any(n.startswith('keep_rfam1_') for n in names)
    full = [j.name for j in pipeline.build_jobs(dict(ds, sal_directions=['KAR', 'ROAR'],
                                                     rfam_directions=['KAR', 'ROAR']), {}) if j.kind == 'cond']
    assert len(full) == 2 * len(names)


def test_seed_copies_the_model_only_and_never_overwrites(tmp_path):
    seed = load('seed_model_tree')
    src, dst = tmp_path / 'src', tmp_path / 'dst'
    (src / '0' / 'maps').mkdir(parents=True)
    for f in seed.MODEL_FILES:
        (src / '0' / f).write_text(f)
    (src / '0' / 'maps' / 'test_saliency_raw.npy').write_text('map')
    seed.seed(str(src), str(dst), [0])
    assert sorted(os.listdir(dst / '0')) == sorted(list(seed.MODEL_FILES) + ['maps'])
    assert os.listdir(dst / '0' / 'maps') == []
    with pytest.raises(FileExistsError):
        seed.seed(str(src), str(dst), [0])
