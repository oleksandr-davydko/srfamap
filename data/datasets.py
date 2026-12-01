import os

import scipy
from scipy import ndimage
import numpy as np
from skimage.io import imread
from skimage.util import img_as_ubyte
from skimage.transform import resize
from skimage.color import rgb2gray
from sklearn.model_selection import train_test_split

from medmnist import PneumoniaMNIST, DermaMNIST, BloodMNIST, OrganSMNIST

import torchvision.datasets as datasets

def load_mnist_digits():
    mnist_trainset = datasets.MNIST(root='./data', train=True, download=True, transform=None)
    mnist_testset = datasets.MNIST(root='./data', train=False, download=True, transform=None)
    train_images = np.asarray([x[0] for x in mnist_trainset])
    train_labels = np.asarray([x[1] for x in mnist_trainset]).reshape((-1, 1))
    test_images = np.asarray([x[0] for x in mnist_testset])
    test_labels = np.asarray([x[1] for x in mnist_testset]).reshape((-1, 1))
    print(train_images.dtype)
    return train_images, train_labels, test_images, test_labels


def build_single_heldout_test_set(images: np.ndarray,
                                  labels: np.ndarray,
                                  test_size: float = 0.15,
                                  random_state: int = 0,
                                  groups: np.ndarray = None):
    # Split into a train/dev pool and a held-out test set.
    #
    # `groups` (one entry per image, e.g. a patient id) makes the split patient-level
    # instead of image-level: every image belonging to a group lands entirely in the
    # train/dev pool or entirely in the test set, never split across the two. Omitting
    # it reproduces the original image-level stratified split -- used for datasets with
    # no repeated-subject structure, where there is nothing to group by.
    #
    # Image-level splitting on a dataset with multiple images per subject (e.g. several
    # scan frames per patient) leaks: near-duplicate frames of the same subject can land
    # on both sides of the split, so the held-out score partly measures memorisation of
    # that subject rather than generalisation. See liver_fatty / liver_fatty_masked.
    #
    # Returns a 6-tuple: (train_dev_images, train_dev_labels, test_images, test_labels,
    # test_indices, train_dev_groups). train_dev_groups is None when `groups` is None,
    # so callers that do not need group-aware downstream splitting can ignore it.
    indices = np.arange(images.shape[0])
    if groups is None:
        train_dev_indices, test_indices, train_dev_labels, test_labels = train_test_split(
            indices,
            labels,
            test_size=test_size,
            random_state=random_state,
            stratify=labels.reshape(-1)
        )
        return (
            images[train_dev_indices],
            train_dev_labels,
            images[test_indices],
            test_labels,
            test_indices,
            None,
        )

    flat_labels = labels.reshape(-1)
    unique_groups, first_seen = np.unique(groups, return_index=True)
    group_labels = flat_labels[first_seen]
    # Sanity check: every image sharing a group id is expected to share its label (e.g.
    # every frame of one patient carries that patient's diagnosis). A violation would
    # mean `groups` is not actually a subject id, so surface it rather than silently
    # producing a split that mixes classes within a group.
    for g, gl in zip(unique_groups, group_labels):
        member_labels = flat_labels[groups == g]
        if not np.all(member_labels == gl):
            raise ValueError(
                'group %r has inconsistent labels %s; grouped splitting assumes one '
                'label per group' % (g, np.unique(member_labels)))

    train_dev_groups_u, test_groups_u = train_test_split(
        unique_groups,
        test_size=test_size,
        random_state=random_state,
        stratify=group_labels,
    )
    is_test = np.isin(groups, test_groups_u)
    train_dev_indices = indices[~is_test]
    test_indices = indices[is_test]
    return (
        images[train_dev_indices],
        labels[train_dev_indices],
        images[test_indices],
        labels[test_indices],
        test_indices,
        groups[train_dev_indices],
    )


def subsample_loaded_dataset(train_dev_images, train_dev_labels,
                             test_images, test_labels, test_ids,
                             total: int, random_state: int = 0,
                             balance: bool = False,
                             train_dev_groups=None):
    """Cut an already-loaded dataset down to ``total`` images.

    The train/dev pool and the held-out test set keep their existing proportion, so the
    protocol is unchanged and only the amount of data shrinks. Intended for turnaround:
    feature extraction and IG both scale with image count, so a 17k-image dataset costs
    hours per condition while a 4k subsample costs minutes.

    ``balance=False`` samples stratified, preserving the source class distribution.
    ``balance=True`` takes an EQUAL number per class instead, which changes the task:
    a class that is rare in the source is no longer rare in the subsample, so metrics
    are not comparable with unbalanced runs. A class with fewer images than the per-class
    quota contributes everything it has, leaving the result short of ``total``.

    Selection is seeded, so every condition in a run sees the same subsample.

    Also returns the subsampled ``train_dev_groups`` alongside the images/labels
    (``None`` if the caller had none), so callers threading patient ids through for a
    grouped train/dev split keep them aligned with the subsample.
    """
    n_train_dev = train_dev_images.shape[0]
    n_test = test_images.shape[0]
    if total >= n_train_dev + n_test and not balance:
        return (train_dev_images, train_dev_labels, test_images, test_labels, test_ids,
                train_dev_groups)

    keep_fraction = total / float(n_train_dev + n_test)
    n_keep_train_dev = max(1, int(round(n_train_dev * keep_fraction)))
    n_keep_test = max(1, total - n_keep_train_dev)

    def pick(labels, n_keep, n_available):
        indices = np.arange(n_available)
        flat = labels.reshape(-1)
        if balance:
            classes = np.unique(flat)
            per_class = max(1, n_keep // len(classes))
            rng = np.random.default_rng(random_state)
            chosen = []
            for label in classes:
                pool = indices[flat == label]
                take = min(per_class, pool.size)
                chosen.append(rng.choice(pool, size=take, replace=False))
            return np.sort(np.concatenate(chosen))
        if n_keep >= n_available:
            return indices
        chosen, _ = train_test_split(indices, train_size=n_keep,
                                     random_state=random_state,
                                     stratify=flat)
        return np.sort(chosen)

    td = pick(train_dev_labels, n_keep_train_dev, n_train_dev)
    te = pick(test_labels, n_keep_test, n_test)
    kept_groups = None if train_dev_groups is None else np.asarray(train_dev_groups)[td]
    return (train_dev_images[td], train_dev_labels[td],
            test_images[te], test_labels[te], np.asarray(test_ids)[te], kept_groups)


def official_train_size(dataset_name: str):
    """Size of the dataset's own published train split, or None if it has no such split.

    load_dataset_with_heldout_test returns the train split concatenated with the val
    split, in that order, so this size is the boundary between them. --official-splits
    cuts there instead of resampling, reproducing the division that published
    benchmarks are scored under.
    """
    if dataset_name == 'medmnist_pneumonia':
        return len(PneumoniaMNIST(split="train", size=64, download=True).labels)
    if dataset_name == 'medmnist_derma':
        return len(DermaMNIST(split="train", size=64, download=True).labels)
    if dataset_name in ('raw_blood_cells', 'medmnist_blood'):
        return len(BloodMNIST(split="train", size=64, download=True).labels)
    return None


# Shortcut sanity-test variants of liver_fatty_masked (see plant_shortcut):
# name -> (glyph set, marks: label -> glyph planted on it; None = each label its own glyph).
SHORTCUT_DATASETS = {
    'liver_fatty_masked_shortcut': ('4', None),
    'liver_fatty_masked_shortcut7': ('7', None),
    'liver_fatty_masked_shortcut10': ('10', None),
    'liver_fatty_masked_shortcut10thick': ('10thick', None),
    'liver_fatty_masked_shortcut16': ('16', None),
    # 2026-11-02: "1" on fatty images only, healthy images unmarked
    'liver_fatty_masked_shortcut16fatty1': ('16', {1: 0}),
    # 2026-11-06: the same, with the glyph in the background outside the liver
    'liver_fatty_masked_shortcut16fatty1out': ('16', {1: 0}),
}
SHORTCUT_OUTSIDE = ('liver_fatty_masked_shortcut16fatty1out',)   # glyph off the tissue

# Datasets whose held-out test set is drawn by build_single_heldout_test_set, so that
# heldout_seed changes it. Every other dataset ships its own test split and ignores it.
_DRAWN_HELDOUT = ('tuberculosis', 'raw_tuberculosis', 'liver_fatty', 'liver_fatty_masked',
                  *SHORTCUT_DATASETS, 'kermany_pneumonia', 'medmnist_derma_binary')


def heldout_is_drawn(dataset_name: str, pool_splits: bool = False) -> bool:
    """True if ``heldout_seed`` selects this dataset's held-out test set."""
    return pool_splits or dataset_name in _DRAWN_HELDOUT


def load_dataset_with_heldout_test(dataset_name: str, data_path: str,
                                   heldout_seed: int = 0, pool_splits: bool = False,
                                   pool_subsample: int = 0, pool_balance: bool = False):
    """Split a dataset into a held-out test set and a train/dev pool.

    ``heldout_seed`` selects WHICH images are held out; 0 reproduces the single fixed
    test set used by every run so far. ``pool_splits`` applies only to datasets that
    ship their own test split (PneumoniaMNIST, BloodMNIST; ``_POOLS``): it merges that
    split back in before drawing, so the held-out set comes from the same distribution as
    training and, with --resample-heldout, is redrawn per split like every drawn dataset.
    It is mutually exclusive with --official-splits, which needs the shipped division
    left intact.

    ``pool_subsample`` (with ``pool_splits``): cut the pool to that many images ONCE, with
    a fixed seed (``subsample_pool_indices``), before the held-out draw, so every split
    draws its held-out set from the same images. subsample_loaded_dataset instead cuts
    after the split, which keeps a shipped test set's proportion but, on a pool redrawn
    per split, would give every split different images.
    """
    if pool_splits and dataset_name not in _POOLS:
        raise ValueError(f'pool_splits is not defined for dataset {dataset_name}')
    if pool_splits:
        images, labels = _POOLS[dataset_name]()
        if pool_subsample:
            keep = subsample_pool_indices(labels, pool_subsample, balance=pool_balance)
            images, labels = images[keep], labels[keep]
        return build_single_heldout_test_set(images, labels, random_state=heldout_seed)
    return _load_dataset_with_shipped_test(dataset_name, data_path, heldout_seed)


def _load_dataset_with_shipped_test(dataset_name: str, data_path: str,
                                    heldout_seed: int = 0):
    if dataset_name == 'tuberculosis':
        images, labels = load_lung_data(data_path)
        return build_single_heldout_test_set(images, labels, random_state=heldout_seed)
    elif dataset_name == 'raw_tuberculosis':
        images, labels = load_raw_tuberculosis_data(data_path)
        return build_single_heldout_test_set(images, labels, random_state=heldout_seed)
    elif dataset_name == 'liver_fatty':
        images, labels, groups = load_data(data_path)
        return build_single_heldout_test_set(images, labels, random_state=heldout_seed,
                                             groups=groups)
    elif dataset_name == 'liver_fatty_masked':
        images, labels, groups = load_liver_masked(data_path)
        return build_single_heldout_test_set(images, labels, random_state=heldout_seed,
                                             groups=groups)
    elif dataset_name in SHORTCUT_DATASETS:
        images, labels, groups = load_liver_masked(data_path)
        glyph, marks = SHORTCUT_DATASETS[dataset_name]
        images, _ = plant_shortcut(images, labels, glyph=glyph, marks=marks,
                                   outside=dataset_name in SHORTCUT_OUTSIDE)
        return build_single_heldout_test_set(images, labels, random_state=heldout_seed,
                                             groups=groups)
    elif dataset_name == 'kermany_pneumonia':
        images, labels, groups = load_kermany_pneumonia(data_path)
        return build_single_heldout_test_set(images, labels, random_state=heldout_seed,
                                             groups=groups)
    elif dataset_name == 'medmnist_pneumonia':
        images, labels, test_images, test_labels = load_medmnist_pneumonia()
        return (images, labels, test_images, test_labels,
                np.arange(test_images.shape[0]), None)
    elif dataset_name == 'medmnist_derma_binary':
        images, labels = load_medmnist_derma_binary()
        return build_single_heldout_test_set(images, labels, random_state=heldout_seed)
    elif dataset_name == 'medmnist_derma':
        images, labels, test_images, test_labels = load_medmnist_derma()
        return (images, labels, test_images, test_labels,
                np.arange(test_images.shape[0]), None)
    elif dataset_name in ('raw_blood_cells', 'medmnist_blood'):
        images, labels, test_images, test_labels = load_medmnist_blood()
        return (images, labels, test_images, test_labels,
                np.arange(test_images.shape[0]), None)
    elif dataset_name == 'brain_mri':
        images, labels, test_images, test_labels = load_brain_mri_data(data_path)
        return (images, labels, test_images, test_labels,
                np.arange(test_images.shape[0]), None)
    elif dataset_name == 'mnist':
        images, labels, test_images, test_labels = load_mnist_digits()
        return (images, labels, test_images, test_labels,
                np.arange(test_images.shape[0]), None)
    raise ValueError(f'Unsupported dataset: {dataset_name}')

def load_data(data_path: str):
    file_name = f'{data_path}/liver.mat'
    mat = scipy.io.loadmat(file_name)
    #mask = nib.load(f'{data_path}/mask.nii').get_fdata()
    images = []
    labels = []
    patient_label = []
    data = mat['data'][0]
    for i in range(55):
        label = data[i][1]
        id = data[i][0]
        for image in data[i][3]:
            patient_label.append(id)
            images.append(img_as_ubyte(resize(image, (256, 256))))
            labels.append(label)
    images = np.asarray(images)
    labels = np.asarray(labels).reshape((-1,1))
    groups = np.asarray(patient_label).reshape(-1)
    return images, labels, groups
    
LIVER_MASK = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'liver_mask.png')


def load_liver_masked(data_path: str):
    """liver_fatty frames multiplied by the fixed 256x256 liver ROI mask: <data_path>/mask.png
    if present, else the copy shipped with the repository (data/liver_mask.png)."""
    file_name = f'{data_path}/liver.mat'
    mat = scipy.io.loadmat(file_name)
    mask_path = f'{data_path}/mask.png'
    mask = img_as_ubyte(imread(mask_path if os.path.exists(mask_path) else LIVER_MASK))
    mask[mask > 0] = 1
    images = []
    labels = []
    patient_label = []
    data = mat['data'][0]
    for i in range(55):
        label = data[i][1]
        id = data[i][0]
        for image in data[i][3]:
            patient_label.append(id)
            images.append(img_as_ubyte(resize(image, (256, 256))) * mask)
            labels.append(label)
    images = np.asarray(images)
    labels = np.asarray(labels).reshape((-1,1))
    groups = np.asarray(patient_label).reshape(-1)
    return images, labels, groups


# Label-revealing glyphs for the shortcut sanity test: "1" on healthy (label 0), "2" on
# fatty (label 1). Within a set both fill the same square box with the same number of lit
# pixels, so the two differ only in shape, not in area or first-order intensity.
# '4' (4x4, 9 lit pixels): the first test, 2026-11-01 -- too small to move the classifier's
# region-wide features (the split-0 model ignored it). '7' (16) and '10' (24): retries; the
# '10' model reached test MCC 0.73 only. '10thick' (10x10, 2-pixel strokes, 43) was not run;
# '16' (16x16, 2-pixel strokes, 72) is the 8x8 pair below scaled up 2x.
SHORTCUT_GLYPHS = {
    '4': {0: ['.##.',
            '#.#.',
            '..#.',
            '####'],
        1: ['.##.',
            '#..#',
            '..#.',
            '####']},
    '7': {0: ['...#...',
            '..##...',
            '.#.#...',
            '#..#...',
            '...#...',
            '...#...',
            '#######'],
        1: ['..###..',
            '.#...#.',
            '.....#.',
            '....#..',
            '...#...',
            '..#....',
            '#######']},
    '10': {0: ['.....#....',
             '....##....',
             '...#.#....',
             '..#..#....',
             '.#...#....',
             '#....#....',
             '.....#....',
             '.....#....',
             '.....#....',
             '##########'],
         1: ['...####...',
             '..#....#..',
             '........#.',
             '........#.',
             '.......#..',
             '......#...',
             '.....#....',
             '...##.....',
             '.#........',
             '##########']},
    '10thick': {0: ['....##....',
                    '...###....',
                    '..####....',
                    '.##.##....',
                    '##..##....',
                    '....##....',
                    '....##....',
                    '....##....',
                    '##########',
                    '##########'],
                1: ['..######..',
                    '.##....##.',
                    '.......##.',
                    '......##..',
                    '.....##...',
                    '....##....',
                    '...##.....',
                    '###.......',
                    '##########',
                    '##########']},
}
_GLYPHS_8 = {0: ['...#....',
                 '..##....',
                 '.#.#....',
                 '#..#....',
                 '...#....',
                 '...#....',
                 '...#....',
                 '########'],
             1: ['..###...',
                 '.#...#..',
                 '.....#..',
                 '....#...',
                 '...#....',
                 '..#.....',
                 '.#......',
                 '########']}
SHORTCUT_GLYPHS = {name: {label: np.array([[ch == '#' for ch in row] for row in rows])
                          for label, rows in glyphs.items()}
                   for name, glyphs in SHORTCUT_GLYPHS.items()}
SHORTCUT_GLYPHS['16'] = {label: np.kron(np.array([[ch == '#' for ch in row] for row in rows]),
                                        np.ones((2, 2), dtype=bool))
                         for label, rows in _GLYPHS_8.items()}
SHORTCUT_VALUE = 233     # above every liver_masked pixel (max 203), so it marks the glyph alone
# Clear pixels between an outside glyph and the tissue: the widest texture neighbourhood
# (GLDM delta 5), so no matrix cell pairs a glyph pixel with a liver pixel.
SHORTCUT_GAP = 5


def plant_shortcut(images: np.ndarray, labels: np.ndarray, glyph: str = '4', seed: int = 0,
                   marks: dict = None, outside: bool = False):
    """Stamp each image's class glyph (set SHORTCUT_GLYPHS[glyph]) at a random window of the
    glyph's size lying wholly on non-zero pixels, or with ``outside`` wholly on background,
    at least SHORTCUT_GAP pixels from any non-zero pixel.

    ``marks`` maps a label to the glyph planted on its images (labels not in it stay
    unmarked); the default plants each label's own glyph. A window is drawn for every image
    either way, so marked images get the same position whatever ``marks`` is.

    Only the glyph's lit pixels are set to SHORTCUT_VALUE; the other pixels of the window
    keep their texture. Positions are drawn once per image with a fixed seed, before any
    split, so an image carries the same stamp in every split and condition. Returns the
    stamped copy and the (row, col) of each window's top-left corner.
    """
    glyphs = SHORTCUT_GLYPHS[glyph]
    size = glyphs[0].shape[0]
    marks = {label: label for label in glyphs} if marks is None else marks
    images = images.copy()
    rng = np.random.default_rng(seed)
    corners = np.zeros((images.shape[0], 2), dtype=np.int64)
    for i, (image, label) in enumerate(zip(images, labels.reshape(-1))):
        # windows free of forbidden pixels, via a 2-D prefix sum of the forbidden map
        forbidden = (ndimage.binary_dilation(image > 0, np.ones((3, 3)), iterations=SHORTCUT_GAP)
                     if outside else image == 0)
        hits = np.pad(forbidden.astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        hits_in_window = (hits[size:, size:] - hits[:-size, size:]
                          - hits[size:, :-size] + hits[:-size, :-size])
        rows, cols = np.nonzero(hits_in_window == 0)
        k = rng.integers(rows.size)
        r, c = rows[k], cols[k]
        if int(label) in marks:
            image[r:r + size, c:c + size][glyphs[marks[int(label)]]] = SHORTCUT_VALUE
        corners[i] = r, c
    return images, corners


def load_kermany_pneumonia(data_path: str):
    """Balanced one-image-per-patient pneumonia set rebuilt from the Kermany source.

    Built by scripts/build_kermany_pneumonia.py; pixels are identical to PneumoniaMNIST's
    64px release for the same source file. One image per patient makes every split
    patient-disjoint; the ids are still returned as groups so the grouped split path
    (and its one-label-per-group check) is used.
    """
    data = np.load(f'{data_path}/kermany_pneumonia_64.npz')
    return data['images'], data['labels'], data['patient_ids']


_PNEUMONIA_POOL = None


def load_medmnist_pneumonia_pool():
    """All PneumoniaMNIST images as one pool, discarding MedMNIST's own division.

    MedMNIST's published test split is not exchangeable with its train/val splits here:
    on the published division the model reaches 0.954 validation accuracy and 0.784 test
    accuracy (MCC 0.882 vs 0.540), and its test split carries a different class balance
    (62.5% positive against 74.2%). Pooling the three splits and drawing the held-out set
    ourselves makes the held-out images a random sample of the distribution trained on.

    Memoised: the caller may re-split this once per iteration, and decoding the 64px
    archive is the expensive part.
    """
    global _PNEUMONIA_POOL
    if _PNEUMONIA_POOL is None:
        splits = [PneumoniaMNIST(split=name, size=64, download=True)
                  for name in ('train', 'val', 'test')]
        images = np.concatenate([d.imgs for d in splits], axis=0).reshape((-1, 64, 64))
        labels = np.concatenate([d.labels for d in splits], axis=0)
        _PNEUMONIA_POOL = (images, labels)
    return _PNEUMONIA_POOL


_BLOOD_POOL = None


def load_medmnist_blood_pool():
    """All BloodMNIST images (train, val and test, 17,092) as one grayscale pool, converted
    as load_medmnist_blood does. Pooled since 2026-11-08 (user decision) so the held-out
    set is redrawn per split as for the other datasets; until then every bloodmnist split
    tested on one class-balanced sample of the shipped test split. Memoised."""
    global _BLOOD_POOL
    if _BLOOD_POOL is None:
        splits = [BloodMNIST(split=name, size=64, download=True) for name in ('train', 'val', 'test')]
        rgb = np.concatenate([d.imgs for d in splits], axis=0)
        labels = np.concatenate([d.labels for d in splits], axis=0)
        images = np.zeros(shape=rgb.shape[:-1])
        for i in range(len(rgb)):
            images[i] = img_as_ubyte(rgb2gray(rgb[i]))
        _BLOOD_POOL = (images, labels)
    return _BLOOD_POOL


def subsample_pool_indices(labels, total: int, balance: bool = False, random_state: int = 0):
    """Sorted indices of ``total`` images of a pool, with a fixed seed: an equal number per
    class (``balance``; a class with fewer contributes all it has) or stratified."""
    flat = np.asarray(labels).reshape(-1)
    indices = np.arange(flat.size)
    if total >= flat.size and not balance:
        return indices
    if balance:
        rng = np.random.default_rng(random_state)
        classes = np.unique(flat)
        per_class = max(1, total // len(classes))
        return np.sort(np.concatenate([rng.choice(indices[flat == c], size=min(per_class, int((flat == c).sum())),
                                                  replace=False) for c in classes]))
    chosen, _ = train_test_split(indices, train_size=total, random_state=random_state, stratify=flat)
    return np.sort(chosen)


# Datasets whose shipped splits --pool-splits merges into one pool before the held-out draw.
_POOLS = {'medmnist_pneumonia': load_medmnist_pneumonia_pool, 'medmnist_blood': load_medmnist_blood_pool}


def load_medmnist_pneumonia():
    train_dataset = PneumoniaMNIST(split="train", size=64, download=True)
    val_dataset = PneumoniaMNIST(split="val", size=64, download=True)
    test_dataset = PneumoniaMNIST(split="test", size=64, download=True)
    images = np.concatenate([train_dataset.imgs, val_dataset.imgs], axis=0).reshape((-1, 64, 64))
    labels = np.concatenate([train_dataset.labels, val_dataset.labels], axis=0)
    test_images = test_dataset.imgs.reshape((-1, 64, 64))
    test_labels = test_dataset.labels
    return images, labels, test_images, test_labels

def load_medmnist_derma():
    # Until 2026-10-20 this loaded OrganSMNIST (abdominal CT organs, 11 classes) by mistake,
    # so every earlier 'medmnist_derma' result is an OrganSMNIST result. DermaMNIST is RGB:
    # converted to grayscale like BloodMNIST.
    train_dataset = DermaMNIST(split="train", size=64, download=True)
    val_dataset = DermaMNIST(split="val", size=64, download=True)
    test_dataset = DermaMNIST(split="test", size=64, download=True)
    images = np.concatenate([train_dataset.imgs, val_dataset.imgs], axis=0)
    labels = np.concatenate([train_dataset.labels, val_dataset.labels], axis=0)
    return (_rgb_to_gray_ubyte(images), labels,
            _rgb_to_gray_ubyte(test_dataset.imgs), test_dataset.labels)


# DermaMNIST (HAM10000) classes grouped for the binary task: 0 actinic keratoses /
# intraepithelial carcinoma, 1 basal cell carcinoma and 4 melanoma are malignant; 2 benign
# keratosis-like lesions, 3 dermatofibroma, 5 melanocytic nevi and 6 vascular lesions benign.
DERMA_MALIGNANT = (0, 1, 4)


def load_medmnist_derma_binary(seed: int = 0):
    """Class-balanced binary DermaMNIST (64x64, grayscale): malignant (1) vs benign (0).

    The shipped train/val/test splits are pooled (10,015 images); every malignant image
    (1,954) is kept and the same number of benign images is drawn with a fixed seed, so all
    splits of a run share one 3,908-image pool and the held-out test set is drawn from it per
    split (--resample-heldout). Note: HAM10000 holds several images of some lesions and
    MedMNIST carries no lesion id, so the draw is image-level; the same lesion can appear
    in both train and test (as in the shipped MedMNIST splits).
    """
    parts = [DermaMNIST(split=s, size=64, download=True) for s in ('train', 'val', 'test')]
    images = np.concatenate([p.imgs for p in parts], axis=0)
    labels = np.concatenate([np.asarray(p.labels).reshape(-1) for p in parts])
    malignant = np.isin(labels, DERMA_MALIGNANT)
    mal_idx = np.flatnonzero(malignant)
    ben_idx = np.random.default_rng(seed).choice(np.flatnonzero(~malignant), size=mal_idx.size, replace=False)
    keep = np.sort(np.concatenate([mal_idx, ben_idx]))
    return _rgb_to_gray_ubyte(images[keep]), malignant[keep].astype(np.int32).reshape((-1, 1))


def _rgb_to_gray_ubyte(images):
    out = np.zeros(shape=images.shape[:-1])
    for i in range(len(images)):
        out[i] = img_as_ubyte(rgb2gray(images[i]))
    return out


def load_medmnist_blood():
    train_dataset = BloodMNIST(split="train", size=64, download=True)
    val_dataset = BloodMNIST(split="val", size=64, download=True)
    test_dataset = BloodMNIST(split="test", size=64, download=True)
    images = np.concatenate([train_dataset.imgs, val_dataset.imgs], axis=0)
    labels = np.concatenate([train_dataset.labels, val_dataset.labels], axis=0)
    images_result = np.zeros(shape=images.shape[:-1])
    test_images_result = np.zeros(shape=test_dataset.imgs.shape[:-1])
    for i in range(len(images)):
        images_result[i] = img_as_ubyte(rgb2gray(images[i]))
    for i in range(len(test_dataset.imgs)):
        test_images_result[i] = img_as_ubyte(rgb2gray(test_dataset.imgs[i]))
    return images_result, labels, test_images_result, test_dataset.labels


def load_lung_data(data_path: str):
    images = np.load(f'{data_path}/images_only_roi.npy')
    labels = np.load(f'{data_path}/labels.npy').astype(np.int32).reshape((-1, 1))
    return images, labels

def load_raw_tuberculosis_data(data_path: str):
    images = np.load(f'{data_path}/images.npy')
    labels = np.load(f'{data_path}/labels.npy').astype(np.int32).reshape((-1, 1))
    return images, labels

def load_brain_mri_data(data_path: str):
    images_train = np.load(f'{data_path}/brain_mri_train.npy')
    images_test = np.load(f'{data_path}/brain_mri_test.npy')
    labels_train = np.load(f'{data_path}/brain_mri_train_labels.npy').astype(np.int32)
    labels_test = np.load(f'{data_path}/brain_mri_test_labels.npy').astype(np.int32)
    return images_train, labels_train.reshape((-1, 1)), images_test, labels_test.reshape((-1, 1))