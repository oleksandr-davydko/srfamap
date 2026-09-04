

import scipy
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
                                  random_state: int = 0):
    indices = np.arange(images.shape[0])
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
    )


def subsample_loaded_dataset(train_dev_images, train_dev_labels,
                             test_images, test_labels, test_ids,
                             total: int, random_state: int = 0,
                             balance: bool = False):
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
    """
    n_train_dev = train_dev_images.shape[0]
    n_test = test_images.shape[0]
    if total >= n_train_dev + n_test and not balance:
        return train_dev_images, train_dev_labels, test_images, test_labels, test_ids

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
    return (train_dev_images[td], train_dev_labels[td],
            test_images[te], test_labels[te], np.asarray(test_ids)[te])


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
        return len(OrganSMNIST(split="train", size=64, download=True).labels)
    if dataset_name in ('raw_blood_cells', 'medmnist_blood'):
        return len(BloodMNIST(split="train", size=64, download=True).labels)
    return None


def load_dataset_with_heldout_test(dataset_name: str, data_path: str,
                                   heldout_seed: int = 0, pool_splits: bool = False):
    """Split a dataset into a held-out test set and a train/dev pool.

    ``heldout_seed`` selects WHICH images are held out; 0 reproduces the single fixed
    test set used by every run so far. ``pool_splits`` applies only to datasets that
    ship their own test split (currently PneumoniaMNIST): it merges that split back in
    before drawing, so the held-out set comes from the same distribution as training.
    It is mutually exclusive with --official-splits, which needs the shipped division
    left intact.
    """
    if pool_splits and dataset_name != 'medmnist_pneumonia':
        raise ValueError(f'pool_splits is not defined for dataset {dataset_name}')
    if pool_splits:
        images, labels = load_medmnist_pneumonia_pool()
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
        images, labels = load_data(data_path)
        return build_single_heldout_test_set(images, labels, random_state=heldout_seed)
    elif dataset_name == 'liver_fatty_masked':
        images, labels = load_liver_masked(data_path)
        return build_single_heldout_test_set(images, labels, random_state=heldout_seed)
    elif dataset_name == 'medmnist_pneumonia':
        images, labels, test_images, test_labels = load_medmnist_pneumonia()
        return images, labels, test_images, test_labels, np.arange(test_images.shape[0])
    elif dataset_name == 'medmnist_derma':
        images, labels, test_images, test_labels = load_medmnist_derma()
        return images, labels, test_images, test_labels, np.arange(test_images.shape[0])
    elif dataset_name in ('raw_blood_cells', 'medmnist_blood'):
        images, labels, test_images, test_labels = load_medmnist_blood()
        return images, labels, test_images, test_labels, np.arange(test_images.shape[0])
    elif dataset_name == 'brain_mri':
        images, labels, test_images, test_labels = load_brain_mri_data(data_path)
        return images, labels, test_images, test_labels, np.arange(test_images.shape[0])
    elif dataset_name == 'mnist':
        images, labels, test_images, test_labels = load_mnist_digits()
        return images, labels, test_images, test_labels, np.arange(test_images.shape[0])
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
    return images, labels
    
def load_liver_masked(data_path: str):
    file_name = f'{data_path}/liver.mat'
    mat = scipy.io.loadmat(file_name)
    mask = img_as_ubyte(imread(f'{data_path}/mask.png'))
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
    return images, labels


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
    train_dataset = OrganSMNIST(split="train", size=64, download=True)
    val_dataset = OrganSMNIST(split="val", size=64, download=True)
    test_dataset = OrganSMNIST(split="test", size=64, download=True)
    images = np.concatenate([train_dataset.imgs, val_dataset.imgs], axis=0)
    labels = np.concatenate([train_dataset.labels, val_dataset.labels], axis=0)
    images_result = np.zeros(shape=images.shape)
    test_images_result = np.zeros(shape=test_dataset.imgs.shape)
    print(images.shape)
    for i in range(len(images)):
        images_result[i] = img_as_ubyte(images[i])
    for i in range(len(test_dataset.imgs)):
        test_images_result[i] = img_as_ubyte(test_dataset.imgs[i])
    return images_result, labels, test_images_result, test_dataset.labels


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