"""Occlusion maps (Zeiler & Fergus 2014) for the radiomics classifier.

A square patch slides over the image; for every position the patch is REMOVED the same way
ROAR/KAR remove pixels -- excluded from the texture-matrix computation (mask == 1), not
painted over -- the radiomic features are recomputed and the base model is re-scored. The
score is the one the SRFAMap's Integrated Gradients explain (--attribution-mode, see
MultiClassIGTarget): 'pairwise' = logit of the predicted class minus logit of the runner-up
(fixed from the intact image), 'ovr_margin' = predicted logit minus logsumexp of the others,
'logit' = the predicted logit itself. A pixel's value is the mean score drop over every
patch that covers it, so positive = removing it hurts the prediction (evidence for the
predicted class), negative = evidence against it.

Patches without any tissue (all pixels 0) are skipped -- excluding background changes no
texture matrix -- and the map is 0 outside tissue.

Extraction (2026-11-11): the occluded copies' texture matrices come from
feature_extraction.get_occluded_texture_matrices -- radiomics_rs computes each copy from the
intact image's matrices, correcting only the cells the patch can change (runs and zones the
patch cuts are followed to their full extent), in parallel over the copies (rayon,
`workers` threads; 0 = RAYON_NUM_THREADS). They equal the full masked recomputation
(tests/test_occluded_matrices.py). Copies are extracted and scored `batch_size` at a time,
the next batch extracted while the current one is scored. torch is held to one CPU thread
meanwhile. (Before, every copy was recomputed from scratch in a process pool and shipped to
the parent as ~2.9 MB of float32 -- ~4 GB per 256x256 image at 7x7 patches.)
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from tqdm import tqdm

from radiomics_saliency.feature_extraction import get_occluded_texture_matrices, get_texture_matrices


# Score names as written to the cache metadata; 'pairwise' keeps the wording of the caches
# made before the target became selectable (2026-10-22), so those stay valid.
TARGETS = {'pairwise': 'pairwise logit margin', 'ovr_margin': 'one-vs-rest logit margin',
           'logit': 'predicted-class logit'}


def occlusion_settings(patch, stride, target='pairwise'):
    """Everything a cached occlusion map depends on besides the model and the images;
    kept next to each cache (maps/<split>_occlusion_raw_meta.json)."""
    return {'method': 'occlusion', 'patch': int(patch), 'stride': int(stride),
            'removal': 'excluded from texture matrices (mask)', 'target': TARGETS[target],
            'background': 'patches without tissue skipped, map 0 outside tissue'}


def default_patch(size, patch=0, stride=0):
    """Patch side 1/8 of the image side (32 px at 256, 8 px at 64) and stride half of it,
    unless given."""
    patch = int(patch) or max(2, int(size) // 8)
    stride = int(stride) or max(1, patch // 2)
    return patch, stride


def patch_positions(size, patch, stride):
    """Top-left corners along one axis; the last patch is flush with the edge so every
    pixel is covered."""
    starts = list(range(0, max(1, size - patch + 1), stride))
    if starts[-1] + patch < size:
        starts.append(size - patch)
    return starts


def _flatten(matrices):
    """Model inputs: per copy, its texture matrices flattened and concatenated in
    configuration order -- RadiomicMatricesVectorizer.transform. `matrices` is one
    (K, rows, cols) array per configuration; returns (K, D) float32."""
    return np.concatenate([np.asarray(m, dtype='float32').reshape(len(m), -1) for m in matrices], axis=1)


class OcclusionExplainer:
    def __init__(self, wrapped_mlp, feature_configs, device, patch, stride, workers=8, batch_size=256,
                 target='pairwise'):
        if target not in TARGETS:
            raise ValueError(f'unknown occlusion target {target!r}; one of {sorted(TARGETS)}')
        self.target = target
        self.wrapped_mlp = wrapped_mlp
        self.feature_configs = feature_configs
        self.device = device
        self.patch, self.stride = int(patch), int(stride)
        self.workers = max(1, int(workers))      # radiomics_rs threads for the occluded copies
        self.batch_size = int(batch_size)
        self._prefetch = None
        self._threads = None

    def __enter__(self):
        self._threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self._prefetch = ThreadPoolExecutor(max_workers=1)     # radiomics_rs releases the GIL
        return self

    def __exit__(self, *exc):
        if self._prefetch is not None:
            self._prefetch.shutdown(wait=True)
            self._prefetch = None
        torch.set_num_threads(self._threads)

    def boxes(self, image):
        tissue = np.asarray(image) > 0
        return [(y, x, self.patch)
                for y in patch_positions(image.shape[0], self.patch, self.stride)
                for x in patch_positions(image.shape[1], self.patch, self.stride)
                if tissue[y:y + self.patch, x:x + self.patch].any()]

    def _intact_vector(self, image):
        return _flatten([np.asarray(m)[None] for m in get_texture_matrices(image, self.feature_configs)])

    def _copy_vectors(self, image, boxes):
        """(len(boxes), D) model inputs of the occluded copies; boxes are (y, x, p)."""
        bounds = np.array([(y, min(y + p, image.shape[0]) - 1, x, min(x + p, image.shape[1]) - 1)
                           for y, x, p in boxes], dtype=np.int64).reshape(-1, 4)
        return _flatten(get_occluded_texture_matrices(image, self.feature_configs, bounds, threads=self.workers))

    @torch.no_grad()
    def _logits(self, vectors):
        out = []
        for start in range(0, len(vectors), self.batch_size):
            batch = torch.from_numpy(np.ascontiguousarray(vectors[start:start + self.batch_size])).to(self.device)
            out.append(self.wrapped_mlp(batch).float().cpu())
        return torch.cat(out).numpy()

    def _all_logits(self, image, boxes):
        """Logits of the intact image (row 0) and of every occluded copy, in box order."""
        image = np.asarray(image)
        chunks = [boxes[i:i + self.batch_size] for i in range(0, len(boxes), self.batch_size)]
        prefetch = self._prefetch or ThreadPoolExecutor(max_workers=1)     # outside `with`: one per call
        pending = prefetch.submit(self._copy_vectors, image, chunks[0]) if chunks else None
        logits = [self._logits(self._intact_vector(image))]
        for i in range(len(chunks)):
            vectors = pending.result()
            if i + 1 < len(chunks):
                pending = prefetch.submit(self._copy_vectors, image, chunks[i + 1])     # extracts while this one is scored
            logits.append(self._logits(vectors))
        if prefetch is not self._prefetch:
            prefetch.shutdown()
        return np.concatenate(logits)

    def _map(self, image, boxes, logits, predicted):
        image = np.asarray(image)
        c = int(predicted)
        others = np.delete(np.arange(logits.shape[1]), c)
        if self.target == 'logit':
            score = logits[:, c]
        elif self.target == 'ovr_margin':
            rest = logits[:, others]
            peak = rest.max(axis=1)
            score = logits[:, c] - (peak + np.log(np.exp(rest - peak[:, None]).sum(axis=1)))
        else:
            r = int(others[np.argmax(logits[0, others])])
            score = logits[:, c] - logits[:, r]
        drop = score[0] - score[1:]
        total = np.zeros(image.shape, dtype='float64')
        count = np.zeros(image.shape, dtype='float64')
        for (y, x, p), d in zip(boxes, drop):
            total[y:y + p, x:x + p] += d
            count[y:y + p, x:x + p] += 1
        result = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
        result[image <= 0] = 0.0
        return result.astype('float32')

    def explain_one(self, image, predicted):
        image = np.asarray(image)
        boxes = self.boxes(image)
        return self._map(image, boxes, self._all_logits(image, boxes), predicted)

    def explain(self, images, predicted_labels, description='Occlusion maps'):
        predicted_labels = np.asarray(predicted_labels).reshape(-1)
        if len(images) == 0:
            return np.zeros((0,) + tuple(np.asarray(images).shape[1:]), dtype='float32')
        return np.stack([self.explain_one(images[i], predicted_labels[i])
                         for i in tqdm(range(len(images)), desc=description)])
