"""--pool-splits for BloodMNIST (2026-11-08): the shipped train/val/test splits pooled, cut once
to a fixed (balanced) subsample, then a stratified 15% held-out set drawn per split."""
import numpy as np
import pytest

from data import datasets


def fake_pool(per_class=(700, 650, 600, 900, 620, 610, 800, 640)):
    labels = np.concatenate([np.full(n, c) for c, n in enumerate(per_class)]).reshape(-1, 1)
    images = np.arange(labels.size, dtype='float64')[:, None, None] * np.ones((1, 4, 4))
    return images, labels


@pytest.fixture
def pool(monkeypatch):
    images, labels = fake_pool()
    monkeypatch.setitem(datasets._POOLS, 'medmnist_blood', lambda: (images, labels))
    return images, labels


def ids(images):
    return set(images[:, 0, 0].astype(int).tolist())


def load(seed):
    return datasets.load_dataset_with_heldout_test('medmnist_blood', '', heldout_seed=seed, pool_splits=True,
                                                   pool_subsample=4000, pool_balance=True)


def test_one_balanced_subsample_and_a_stratified_15_percent_heldout(pool):
    train_dev, train_dev_labels, test, test_labels, test_ids, groups = load(0)
    assert len(train_dev) == 3400 and len(test) == 600 and groups is None
    assert np.bincount(test_labels.reshape(-1)).tolist() == [75] * 8
    assert np.bincount(train_dev_labels.reshape(-1)).tolist() == [425] * 8
    assert not ids(train_dev) & ids(test)


def test_every_split_draws_from_the_same_images_but_holds_out_others(pool):
    first, second = load(0), load(1)
    assert ids(first[0]) | ids(first[2]) == ids(second[0]) | ids(second[2])
    assert ids(first[2]) != ids(second[2])
    again = load(1)
    assert ids(again[2]) == ids(second[2])


def test_test_ids_index_the_subsampled_pool(pool):
    images, labels = pool
    keep = datasets.subsample_pool_indices(labels, 4000, balance=True)
    _, _, test, _, test_ids, _ = load(3)
    assert np.array_equal(images[keep][test_ids], test)


def test_a_dataset_without_a_pool_is_refused():
    with pytest.raises(ValueError):
        datasets.load_dataset_with_heldout_test('liver_fatty', '', pool_splits=True)
    assert datasets.heldout_is_drawn('medmnist_blood', pool_splits=True)


def test_unbalanced_pool_subsample_is_stratified():
    _, labels = fake_pool()
    keep = datasets.subsample_pool_indices(labels, 1000)
    counts = np.bincount(labels.reshape(-1)[keep])
    expected = np.bincount(labels.reshape(-1)) * 1000 / labels.size
    assert len(keep) == 1000 and np.all(np.abs(counts - expected) <= 1)
    assert np.array_equal(keep, datasets.subsample_pool_indices(labels, 1000))
