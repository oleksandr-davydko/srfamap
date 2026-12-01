"""Shared RFAM map store (engines/rfam_store.py): maps per (image, feature) built once, split
caches as references into it, assembled by rfam_engine.load_rank_cache."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from radiomics_saliency import config
from radiomics_saliency.engines import rfam_engine, rfam_store
from radiomics_saliency.steps import features as fs

from experiments.common import build_rfam_store as builder  # noqa: E402


@pytest.fixture
def sliding(monkeypatch):
    monkeypatch.setattr(config, 'activation_method', 'sliding')
    monkeypatch.setattr(config, 'activation_backend', 'radiomics_rs')
    monkeypatch.setattr(config, 'activation_bin_width', 1)
    monkeypatch.setattr(config, 'activation_kernel_radius', 3)
    monkeypatch.setattr(config, 'activation_median_threshold', False)
    monkeypatch.setattr(config, 'activation_ig_steps', 20)


def the_map(image, index):
    return (image.astype('float32') + 1000 * index)


class Generator:
    """Ranks image i's features as (i, i+1, i+2) offsets of a per-image base; maps are a
    deterministic function of (image, feature), as a sliding-window RFAM is."""

    def __init__(self, ranking):
        self.feature_configs = fs.build_extraction_parameters(8)
        self.ranking = ranking
        self.built = []

    def rank_activation_features(self, features, target, selections):
        return [self.ranking[int(features[0])][s] for s in selections]

    def activation_maps_of(self, image, indices, medians):
        self.built.append(tuple(indices))
        return [the_map(image, i) for i in indices], ['x'] * len(indices)


def images():
    return np.stack([np.full((8, 8), v, dtype='uint8') for v in (3, 5, 7)])


def run(tmp_path, split, generator, ranks=(1, 2, 3)):
    model_path = str(tmp_path / 'tree' / str(split))
    os.makedirs(model_path, exist_ok=True)
    features = np.arange(3).reshape(3, 1)
    return model_path, rfam_engine.generate_and_cache_activation_ranks(
        images(), features, np.zeros(3), None, generator, model_path, 'train', set(ranks))


RANKING = {0: {1: 4, 2: 9, 3: 2}, 1: {1: 4, 2: 2, 3: 9}, 2: {1: 9, 2: 4, 3: 7}}


def test_store_round_trip_and_extras(tmp_path):
    d = str(tmp_path / 'store')
    rfam_store.write_feature(d, 4, ['a', 'b'], [np.ones((2, 2)), 2 * np.ones((2, 2))])
    store = rfam_store.RfamStore(d)
    assert (store.get('b', 4) == 2).all() and store.get('c', 4) is None and store.get('a', 5) is None
    rfam_store.write_extra(d, 'c', 4, 3 * np.ones((2, 2)))
    assert (rfam_store.RfamStore(d).get('c', 4) == 3).all()


def test_the_same_image_has_the_same_key_and_another_image_another():
    a, b = images()[0], images()[1]
    assert rfam_store.image_key(a.copy()) == rfam_store.image_key(a) != rfam_store.image_key(b)


def test_store_caches_are_references_and_load_as_the_maps(tmp_path, sliding, monkeypatch):
    monkeypatch.setattr(config, 'rfam_store', True)
    generator = Generator(RANKING)
    model_path, result = run(tmp_path, 0, generator)
    path = rfam_engine.rank_file_path(model_path, 'train', 2)
    refs = np.load(path)
    meta = json.load(open(rfam_engine.rank_meta_path(path)))
    assert refs.tolist() == [9, 2, 4] and meta['format'] == 'store_ref' and meta['activation_ig_steps'] == 20
    assert meta['store'] == rfam_store.store_dir(model_path, rfam_engine.rfam_variant())
    expected = np.stack([the_map(im, RANKING[i][2]) for i, im in enumerate(images())])
    assert np.array_equal(result[2], expected)
    assert np.array_equal(rfam_engine.load_rank_cache(path), expected)
    names = pd.read_csv(f'{model_path}/maps/train_activation_top_features.csv', sep=';')
    assert names.shape == (3, 4)


def test_a_second_split_takes_its_maps_from_the_store(tmp_path, sliding, monkeypatch):
    monkeypatch.setattr(config, 'rfam_store', True)
    first = Generator(RANKING)
    run(tmp_path, 0, first)
    assert len(first.built) == 9            # nothing stored yet: every map built once
    second = Generator(RANKING)
    _, result = run(tmp_path, 1, second)
    assert second.built == [] and result[1].shape == (3, 8, 8)
    other = Generator({0: {1: 5, 2: 9, 3: 2}, 1: {1: 4, 2: 2, 3: 9}, 2: {1: 9, 2: 4, 3: 7}})
    _, result = run(tmp_path, 2, other)
    assert other.built == [(5,)] and np.array_equal(result[1][0], the_map(images()[0], 5))


def test_builder_feature_files_are_found(tmp_path, sliding, monkeypatch):
    monkeypatch.setattr(config, 'rfam_store', True)
    model_path = str(tmp_path / 'tree' / '0')
    d = rfam_store.store_dir(model_path, rfam_engine.rfam_variant())
    keys = [rfam_store.image_key(im) for im in images()]
    for index in (2, 4, 7, 9):
        rfam_store.write_feature(d, index, keys, [the_map(im, index) for im in images()])
    generator = Generator(RANKING)
    run(tmp_path, 0, generator)
    assert generator.built == []


def test_plain_caches_load_unchanged(tmp_path, sliding):
    generator = Generator(RANKING)
    generator.generate_activation_map = lambda image, features, medians, target, top_features=1, selections=None: (
        [the_map(image, RANKING[int(features[0])][r]) for r in range(1, top_features + 1)], ['glcm Idm'] * top_features)
    model_path, result = run(tmp_path, 0, generator)
    path = rfam_engine.rank_file_path(model_path, 'train', 1)
    assert np.load(path).shape == (3, 8, 8)
    assert np.array_equal(rfam_engine.load_rank_cache(path), result[1])


def test_the_store_refuses_model_dependent_maps(monkeypatch):
    monkeypatch.setattr(config, 'activation_method', 'sliding')
    monkeypatch.setattr(config, 'activation_median_threshold', True)
    with pytest.raises(ValueError):
        rfam_store.check_variant()
    monkeypatch.setattr(config, 'activation_method', 'vuong')      # raw patch maps, thresholded on loading
    rfam_store.check_variant()


@pytest.fixture
def vuong(monkeypatch):
    monkeypatch.setattr(config, 'activation_method', 'vuong')
    monkeypatch.setattr(config, 'vuong_patch_size', 7)
    monkeypatch.setattr(config, 'vuong_min_roi_fraction', 1 / 3)
    monkeypatch.setattr(config, 'activation_median_threshold', False)
    monkeypatch.setattr(config, 'activation_ig_steps', 20)
    monkeypatch.setattr(config, 'rfam_store', True)


def vuong_images():
    """Images with background (0) so the ROI matters; pixel values spread over the threshold."""
    rng = np.random.default_rng(0)
    out = rng.integers(1, 64, (3, 8, 8)).astype('uint8')
    out[:, :2, :] = 0
    return out


def vuong_raw(image, index):
    raw = image.astype('float32') + index
    raw[3, 3] = np.nan                       # an undefined patch value inside the ROI
    return np.where(image > 0, raw, np.nan).astype('float32')


class VuongGenerator(Generator):
    """Vuong maps: raw patch values thresholded at a per-split median of the feature."""

    def __init__(self, ranking, medians):
        super().__init__(ranking)
        self.medians = medians

    def vuong_patch_map(self, image, index):
        self.built.append((index,))
        return vuong_raw(image, index)

    def activation_threshold(self, medians, index):
        return self.medians[index]


def run_vuong(tmp_path, split, generator):
    model_path = str(tmp_path / 'tree' / str(split))
    os.makedirs(model_path, exist_ok=True)
    return model_path, rfam_engine.generate_and_cache_activation_ranks(
        vuong_images(), np.arange(3).reshape(3, 1), np.zeros(3), None, generator, model_path, 'train', {1, 2, 3})


def test_vuong_store_gives_each_split_its_own_binary_maps(tmp_path, vuong):
    """One raw map per (image, feature) in the store; each split binarises it at its own
    training median, exactly as saliency_engine.median_activation would."""
    from radiomics_saliency.engines.saliency_engine import median_activation
    first = VuongGenerator(RANKING, {i: 30.0 for i in range(10)})
    model_path, result = run_vuong(tmp_path, 0, first)
    assert len(first.built) == 9
    for r in (1, 2, 3):
        expected = np.stack([median_activation(vuong_raw(im, RANKING[i][r]), im, 30.0)
                             for i, im in enumerate(vuong_images())])
        assert set(np.unique(expected)) == {0.0, 1.0}
        assert np.array_equal(result[r], expected)
        path = rfam_engine.rank_file_path(model_path, 'train', r)
        assert json.load(open(rfam_engine.rank_meta_path(path)))['thresholds'] == [30.0] * 3
        assert np.array_equal(rfam_engine.load_rank_cache(path), expected)
    stored = rfam_store.RfamStore(rfam_store.store_dir(model_path, 'vuong_p7')).get(rfam_store.image_key(vuong_images()[0]), 4)
    assert np.isnan(stored[:2]).all() and not np.isnan(stored[2:3]).any()      # raw values, NaN outside the ROI

    second = VuongGenerator(RANKING, {i: 50.0 for i in range(10)})      # another training cohort
    model_path2, result2 = run_vuong(tmp_path, 1, second)
    assert second.built == []
    expected2 = np.stack([median_activation(vuong_raw(im, RANKING[i][1]), im, 50.0)
                          for i, im in enumerate(vuong_images())])
    assert np.array_equal(result2[1], expected2) and not np.array_equal(result2[1], result[1])
    assert np.array_equal(rfam_engine.load_rank_cache(rfam_engine.rank_file_path(model_path2, 'train', 1)), expected2)


def test_binarize_matches_median_activation():
    from radiomics_saliency.engines.saliency_engine import median_activation
    image = vuong_images()[1]
    raw = vuong_raw(image, 2)
    assert np.array_equal(rfam_store.binarize(raw, 25.0), median_activation(raw, image, 25.0))


def binary_generator(medians):
    """A plain (no store) Vuong generator: binary maps from vuong_raw at a fixed threshold."""
    from radiomics_saliency.engines.saliency_engine import median_activation
    generator = Generator(RANKING)
    generator.generate_activation_map = lambda image, features, med, target, top_features=1, selections=None: (
        [median_activation(vuong_raw(image, RANKING[int(features[0])][r]), image, medians)
         for r in range(1, top_features + 1)], ['glcm Idm'] * top_features)
    return generator


def test_plain_vuong_caches_are_packed_bits(tmp_path, vuong, monkeypatch):
    monkeypatch.setattr(config, 'rfam_store', False)
    model_path, result = run_vuong(tmp_path, 0, binary_generator(30.0))
    for r in (1, 2, 3):
        path = rfam_engine.rank_file_path(model_path, 'train', r)
        meta = json.load(open(rfam_engine.rank_meta_path(path)))
        stored = np.load(path)
        assert meta['format'] == 'packbits' and meta['shape'] == [3, 8, 8] and meta['activation_ig_steps'] == 20
        assert stored.dtype == np.uint8 and stored.shape == (3, 8, 1)
        loaded = rfam_engine.load_rank_cache(path)
        assert loaded.dtype == np.float32 and set(np.unique(loaded)) == {0.0, 1.0}
        assert np.array_equal(loaded, result[r])
    _, again = run_vuong(tmp_path, 0, binary_generator(99.0))     # cached: not rebuilt
    assert np.array_equal(again[1], result[1])


def test_pack_binary_round_trip_and_refusal():
    rng = np.random.default_rng(1)
    maps = (rng.random((4, 5, 13)) > 0.5).astype('float32')          # width not a multiple of 8
    packed = rfam_engine.pack_binary(maps)
    assert packed.shape == (4, 5, 2) and np.array_equal(rfam_engine.unpack_binary(packed, maps.shape), maps)
    assert rfam_engine.pack_binary(maps * 0.5) is None


def test_sliding_caches_are_not_packed(tmp_path, sliding):
    generator = Generator(RANKING)
    generator.generate_activation_map = lambda image, features, medians, target, top_features=1, selections=None: (
        [np.ones((8, 8), dtype='float32') for _ in range(top_features)], ['glcm Idm'] * top_features)
    model_path, _ = run(tmp_path, 0, generator)
    path = rfam_engine.rank_file_path(model_path, 'train', 1)
    assert np.load(path).dtype == np.float32
    assert 'format' not in json.load(open(rfam_engine.rank_meta_path(path)))


from experiments.common import pack_vuong_caches as packer  # noqa: E402


def test_packer_converts_store_and_float_caches(tmp_path, vuong, monkeypatch):
    model_path, result = run_vuong(tmp_path, 0, VuongGenerator(RANKING, {i: 30.0 for i in range(10)}))
    monkeypatch.setattr(config, 'rfam_store', False)
    float_path = str(tmp_path / 'tree' / '1' / 'maps' / os.path.basename(rfam_engine.rank_file_path(model_path, 'train', 1)))
    os.makedirs(os.path.dirname(float_path))
    rfam_engine._write_rank_cache(float_path, result[1], {'activation_ig_steps': 20})
    tree = str(tmp_path / 'tree')
    assert len(packer.caches(tree, 'vuong_p7')) == 3 + 1
    assert packer.convert(float_path, dry_run=True)[0] == 'would pack'
    assert np.load(float_path).dtype == np.float32                     # dry run writes nothing
    for path in packer.caches(tree, 'vuong_p7'):
        assert packer.convert(path)[0] == 'packed'
        assert json.load(open(rfam_engine.rank_meta_path(path)))['format'] == 'packbits'
    for r in (1, 2, 3):
        assert np.array_equal(rfam_engine.load_rank_cache(rfam_engine.rank_file_path(model_path, 'train', r)), result[r])
    assert np.array_equal(rfam_engine.load_rank_cache(float_path), result[1])
    assert {packer.convert(p)[0] for p in packer.caches(tree, 'vuong_p7')} == {'skipped'}


def test_builder_work_list_and_assignment(tmp_path):
    pd.DataFrame({'image': ['a', 'b'], '1_s20': [4, 4], '2_s20': [9, 2], '1_s5': [0, 0], '2_s5': [0, 0]}).to_csv(
        tmp_path / 'ranks_t_0.csv', index=False)
    pd.DataFrame({'image': ['a', 'c'], '1_s20': [4, 9], '2_s20': [2, 9], '1_s5': [0, 0], '2_s5': [0, 0]}).to_csv(
        tmp_path / 'ranks_t_1.csv', index=False)
    work, n = builder.work_list(str(tmp_path), 't', [1, 2], 20)
    assert n == 2 and work == {4: {'a', 'b'}, 9: {'a', 'c'}, 2: {'a', 'b'}}
    parts = [builder.assign(work, w, 2) for w in range(2)]
    assert sorted(parts[0] + parts[1]) == [2, 4, 9] and not set(parts[0]) & set(parts[1])
