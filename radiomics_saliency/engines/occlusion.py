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

Throughput (measured 2026-10-18 on AICL6, liver 256x256, 164 occluded copies per image, GPUs
shared with the grid): the texture matrices are computed in a CPU process pool and returned
already flattened into the model's input vector (what RadiomicMatricesVectorizer.transform
does -- doing it in the parent took ~8 s per image); the next image's extraction runs while
the current one is scored; torch is held to one CPU thread meanwhile, as 160 spinning
intra-op threads in the parent slowed everything on the loaded host.
"""
import multiprocessing as mp

import numpy as np
import torch
from tqdm import tqdm

from radiomics_saliency.feature_extraction import get_texture_matrices

_WORKER = {}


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


def _init_worker(feature_configs):
    _WORKER['configs'] = feature_configs
    torch.set_num_threads(1)


def _vector(args):
    """The model input of one (occluded) image: its texture matrices, flattened and
    concatenated in configuration order -- RadiomicMatricesVectorizer.transform."""
    image, box = args
    mask = None
    if box is not None:
        y, x, p = box
        mask = np.zeros(image.shape, dtype=np.uint8)
        mask[y:y + p, x:x + p] = 1
    matrices = get_texture_matrices(image, _WORKER['configs'], mask=mask)
    return np.concatenate([np.asarray(m, dtype='float32').ravel() for m in matrices])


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
        self.workers = max(1, int(workers))
        self.batch_size = int(batch_size)
        self._pool = None
        self._threads = None

    def __enter__(self):
        self._threads = torch.get_num_threads()
        torch.set_num_threads(1)
        if self.workers > 1:
            # fork: the workers only run the CPU texture extraction (never CUDA), and a
            # forked worker does not re-import the CLI script as spawn would.
            method = 'fork' if 'fork' in mp.get_all_start_methods() else 'spawn'
            self._pool = mp.get_context(method).Pool(
                self.workers, initializer=_init_worker, initargs=(self.feature_configs,))
        else:
            _WORKER['configs'] = self.feature_configs
        return self

    def __exit__(self, *exc):
        if self._pool is not None:
            self._pool.close()
            self._pool.join()
            self._pool = None
        torch.set_num_threads(self._threads)

    def boxes(self, image):
        tissue = np.asarray(image) > 0
        return [(y, x, self.patch)
                for y in patch_positions(image.shape[0], self.patch, self.stride)
                for x in patch_positions(image.shape[1], self.patch, self.stride)
                if tissue[y:y + self.patch, x:x + self.patch].any()]

    def _submit(self, image):
        """Start the extraction of the intact image and all its occluded copies; returns
        (boxes, handle) where handle.get() gives the input vectors."""
        image = np.asarray(image)
        boxes = self.boxes(image)
        items = [(image, None)] + [(image, b) for b in boxes]
        if self._pool is None:
            vectors = [_vector(i) for i in items]
            return boxes, type('Done', (), {'get': lambda self: vectors})()
        chunk = max(1, len(items) // (4 * self.workers))
        return boxes, self._pool.map_async(_vector, items, chunksize=chunk)

    @torch.no_grad()
    def _logits(self, vectors):
        vectors = np.stack(vectors)
        out = []
        for start in range(0, len(vectors), self.batch_size):
            batch = torch.from_numpy(vectors[start:start + self.batch_size]).to(self.device)
            out.append(self.wrapped_mlp(batch).float().cpu())
        return torch.cat(out).numpy()

    def _map(self, image, boxes, vectors, predicted):
        image = np.asarray(image)
        logits = self._logits(vectors)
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
        boxes, handle = self._submit(image)
        return self._map(image, boxes, handle.get(), predicted)

    def explain(self, images, predicted_labels, description='Occlusion maps'):
        predicted_labels = np.asarray(predicted_labels).reshape(-1)
        if len(images) == 0:
            return np.zeros((0,) + tuple(np.asarray(images).shape[1:]), dtype='float32')
        maps = []
        pending = self._submit(images[0])
        for i in tqdm(range(len(images)), desc=description):
            boxes, handle = pending
            vectors = handle.get()
            if i + 1 < len(images):
                pending = self._submit(images[i + 1])      # extracts while this one is scored
            maps.append(self._map(images[i], boxes, vectors, predicted_labels[i]))
        return np.stack(maps)
