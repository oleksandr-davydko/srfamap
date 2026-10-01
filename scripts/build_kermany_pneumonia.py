"""Rebuild a leakage-free pneumonia dataset from the Kermany/Zhang chest X-ray source.

PneumoniaMNIST cannot be split by patient: its npz carries no patient ids, and its
train/val division was drawn per image, so ~70% of val images belong to a patient that
also appears in train. This script goes back to the source folders instead, where every
file is named LABEL-PATIENTID-IMAGENO.jpeg, and builds a dataset with exactly one image
per patient. With one image per patient, any split of it -- including every Monte-Carlo
train/dev/test redraw -- is patient-disjoint by construction.

Steps, all seeded:
  1. Pool the source train/ and test/ folders; the published division is discarded.
  2. Group files by patient id. Label is binary: NORMAL=0, PNEUMONIA=1. A patient with
     both BACTERIA and VIRUS images is one pneumonia patient (their image numbers run on
     across the two labels, so they are the same person).
  3. Pick ONE image per patient uniformly at random.
  4. Balance classes by randomly dropping patients of the larger class.
  5. Preprocess exactly as MedMNIST: grayscale, centre crop to the short edge, resize
     to 64x64 by default.

Caveat that no rebuild can remove: ids are only as good as the source's anonymisation.
If one person was given different ids in the source train/ and test/ folders, they
would count as two patients here.

Output npz keys: images (N,S,S) uint8, labels (N,1) uint8, patient_ids (N,) str,
files (N,) str (source split/folder/file), subtypes (N,) str (NORMAL/BACTERIA/VIRUS).
"""
import argparse
import collections
import os
import re

import numpy as np
from PIL import Image

FILE_PATTERN = re.compile(r'^([A-Z]+)-(\d+)-(\d+)\.jpe?g$', re.IGNORECASE)
FOLDERS = ('NORMAL', 'PNEUMONIA')


def collect_patients(source_root):
    """Map patient id -> list of (relative path, subtype), checking one class per patient."""
    patients = collections.defaultdict(list)
    for split in ('train', 'test'):
        for folder in FOLDERS:
            directory = os.path.join(source_root, split, folder)
            for name in sorted(os.listdir(directory)):
                if name.startswith('.'):
                    continue
                match = FILE_PATTERN.match(name)
                if match is None:
                    raise ValueError(f'unexpected file name {split}/{folder}/{name}')
                subtype = match.group(1).upper()
                if (subtype == 'NORMAL') != (folder == 'NORMAL'):
                    raise ValueError(f'{name} is in folder {folder}')
                patients[match.group(2)].append((f'{split}/{folder}/{name}', subtype))
    for patient_id, entries in patients.items():
        classes = {subtype == 'NORMAL' for _, subtype in entries}
        if len(classes) > 1:
            raise ValueError(f'patient {patient_id} has both NORMAL and pneumonia images')
    return patients


def preprocess(path, size):
    # Reproduces PneumoniaMNIST's 64px release pixel-for-pixel (verified against matched
    # source files): centre crop whose offset uses Python's round() -- floor or ceil
    # shift the crop by one pixel on odd margins -- then a single PIL bilinear resize.
    image = Image.open(path).convert('L')
    width, height = image.size
    side = min(width, height)
    left, top = int(round((width - side) / 2)), int(round((height - side) / 2))
    image = image.crop((left, top, left + side, top + side))
    return np.asarray(image.resize((size, size), Image.BILINEAR), dtype=np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--source', required=True,
                        help='chest_xray directory holding train/ and test/')
    parser.add_argument('--out', required=True, help='output .npz path')
    parser.add_argument('--size', type=int, default=64)
    parser.add_argument('--seed', type=int, default=0,
                        help='selects which image represents each patient and which '
                             'patients the balancing drops')
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    patients = collect_patients(args.source)
    by_label = {0: [], 1: []}
    for patient_id in sorted(patients):
        entries = patients[patient_id]
        label = 0 if entries[0][1] == 'NORMAL' else 1
        by_label[label].append((patient_id, entries[rng.integers(len(entries))]))
    print(f'patients before balancing: NORMAL={len(by_label[0])} '
          f'PNEUMONIA={len(by_label[1])}')

    per_class = min(len(v) for v in by_label.values())
    rows = []
    for label, candidates in by_label.items():
        keep = np.sort(rng.choice(len(candidates), size=per_class, replace=False))
        rows += [(label, *candidates[i]) for i in keep]

    images = np.stack([preprocess(os.path.join(args.source, rel), args.size)
                       for _, _, (rel, _) in rows])
    labels = np.array([r[0] for r in rows], dtype=np.uint8).reshape(-1, 1)
    patient_ids = np.array([r[1] for r in rows])
    files = np.array([r[2][0] for r in rows])
    subtypes = np.array([r[2][1] for r in rows])
    assert np.unique(patient_ids).size == len(rows)

    np.savez_compressed(args.out, images=images, labels=labels, patient_ids=patient_ids,
                        files=files, subtypes=subtypes)
    print(f'wrote {args.out}: {len(rows)} images, {per_class} per class, '
          f'{args.size}x{args.size}')
    print('subtypes:', dict(collections.Counter(subtypes.tolist())))
    print('source split:', dict(collections.Counter(f.split('/')[0] for f in files)))


if __name__ == '__main__':
    main()
