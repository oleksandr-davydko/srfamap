"""Class-balanced binary DermaMNIST (malignant vs benign) and the medmnist_derma loader fix."""
import numpy as np

from data import datasets


class FakeDerma:
    """Stands in for medmnist.DermaMNIST: 7 classes, RGB 64x64, sizes per split."""
    counts = {'train': [6, 9, 20, 2, 19, 100, 3], 'val': [1, 2, 3, 1, 3, 15, 1], 'test': [2, 3, 6, 1, 6, 30, 1]}

    def __init__(self, split, size, download):
        labels = np.concatenate([np.full(n, c) for c, n in enumerate(self.counts[split])])
        rng = np.random.default_rng(len(labels))
        self.labels = labels.reshape(-1, 1)
        self.imgs = rng.integers(10, 250, (len(labels), size, size, 3)).astype(np.uint8)
        # mark each image with its class so the label mapping can be checked from the pixels
        self.imgs[:, 0, 0, :] = labels[:, None] * 30 + 10


def test_binary_pool_is_balanced_malignant_vs_benign(monkeypatch):
    monkeypatch.setattr(datasets, 'DermaMNIST', FakeDerma)
    images, labels = datasets.load_medmnist_derma_binary()
    all_counts = np.sum([FakeDerma.counts[s] for s in FakeDerma.counts], axis=0)
    n_malignant = int(sum(all_counts[c] for c in datasets.DERMA_MALIGNANT))
    assert images.shape == (2 * n_malignant, 64, 64) and labels.shape == (2 * n_malignant, 1)
    assert np.bincount(labels.ravel()).tolist() == [n_malignant, n_malignant]
    # every malignant image is kept; deterministic
    images2, labels2 = datasets.load_medmnist_derma_binary()
    np.testing.assert_array_equal(images, images2)
    np.testing.assert_array_equal(labels, labels2)


def test_binary_labels_follow_the_class_grouping(monkeypatch):
    monkeypatch.setattr(datasets, 'DermaMNIST', FakeDerma)
    raw = np.concatenate([FakeDerma(s, 64, True).imgs for s in ('train', 'val', 'test')])
    raw_labels = np.concatenate([FakeDerma(s, 64, True).labels.ravel() for s in ('train', 'val', 'test')])
    gray = datasets._rgb_to_gray_ubyte(raw)
    images, labels = datasets.load_medmnist_derma_binary()
    # find each kept image in the full gray pool and check its binary label against its class
    index = {img.tobytes(): i for i, img in enumerate(gray)}
    for img, lab in zip(images, labels.ravel()):
        cls = raw_labels[index[img.tobytes()]]
        assert lab == int(cls in datasets.DERMA_MALIGNANT)


def test_heldout_is_drawn_per_split_and_stratified(monkeypatch):
    monkeypatch.setattr(datasets, 'DermaMNIST', FakeDerma)
    assert datasets.heldout_is_drawn('medmnist_derma_binary')
    a = datasets.load_dataset_with_heldout_test('medmnist_derma_binary', '', heldout_seed=0)
    b = datasets.load_dataset_with_heldout_test('medmnist_derma_binary', '', heldout_seed=1)
    assert not np.array_equal(a[4], b[4])
    counts = np.bincount(a[3].ravel())
    assert abs(int(counts[0]) - int(counts[1])) <= 1


def test_medmnist_derma_loads_dermamnist_not_organsmnist(monkeypatch):
    monkeypatch.setattr(datasets, 'DermaMNIST', FakeDerma)
    monkeypatch.setattr(datasets, 'OrganSMNIST', None)
    images, labels, test_images, test_labels = datasets.load_medmnist_derma()
    assert images.shape[1:] == (64, 64) and images.shape[0] == sum(FakeDerma.counts['train']) + sum(FakeDerma.counts['val'])
    assert test_images.shape[0] == sum(FakeDerma.counts['test'])
