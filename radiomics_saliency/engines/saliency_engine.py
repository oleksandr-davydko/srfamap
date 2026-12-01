"""Integrated-Gradients saliency (SRFAMap) generation.

Owns ``SaliencyMapGenerator``, the shared IG-machinery class: it holds both the
saliency-generation methods (used by this module's ``generate_and_cache_saliency_maps``)
and the RFAM-generation methods (used by ``engines/rfam_engine.py``). The two are not
split into separate classes because they share state -- the model, device, and feature
configs -- and RFAM's own Integrated-Gradients pass (``class_model_integrated_gradients``)
is built in the same constructor as saliency's. See ``engines/rfam_engine.py`` for the
RFAM-specific module-level functions that operate on this class from outside.

Moved out of ``radiomics_saliency/saliency.py`` (no behavior change) as part of splitting
that file into an engine layer.
"""
import json
import os
import sys
import time

import numpy as np
import quantus
import SimpleITK as sitk
import torch
from captum.attr import IntegratedGradients
from radiomics.featureextractor import RadiomicsFeatureExtractor
from tqdm import tqdm

from radiomics_saliency import config
from radiomics_saliency.engines import voxel_features, vuong_rfam
from radiomics_saliency.engines.faithfulness import faithfulness_estimate, model_predict
from radiomics_saliency.feature_extraction import (
    get_high_order_feature_number,
    get_mapping_method,
    get_method_features_list,
    get_texture_matrices,
    prepare_radiomics_rs_attributions,
    prepare_radiomics_rs_image,
    share_attributions,
)
from radiomics_saliency.models import MultiClassIGTarget, RadiomicMatricesVectorizer, RadiomicsMLPExplanationWrapper
from nn.pytorch.radiomics import ngtdm


def packed_nodes(n_steps: int, power: int):
    """Quadrature nodes and weights on [0, 1] packed near both ends: Gauss-Legendre nodes
    u_k with weights w_k, mapped through a(u) = u^p / (u^p + (1 - u)^p), weights
    w_k * a'(u_k) with a'(u) = p (u (1 - u))^(p - 1) / (u^p + (1 - u)^p)^2. power 1 is
    plain Gauss-Legendre. Returns (alphas, weights) as float64 numpy arrays."""
    u, w = np.polynomial.legendre.leggauss(int(n_steps))
    u, w = (u + 1) / 2, w / 2
    if power == 1:
        return u, w
    up, vp = u ** power, (1 - u) ** power
    alphas = up / (up + vp)
    weights = w * power * (u * (1 - u)) ** (power - 1) / (up + vp) ** 2
    return alphas, weights


class PackedIntegratedGradients:
    """Integrated Gradients on the straight path baseline -> input with nodes packed near
    both path ends (``packed_nodes``; config.ig_rule = 'packed'). Same call signature as
    the subset of captum's ``IntegratedGradients.attribute`` used here, and the same
    step-major layout of the expanded batch (row k*N + i = node k of example i), which
    MultiClassIGTarget's target tiling relies on. Like captum without
    internal_batch_size, all n_steps x N points go through one forward/backward."""

    def __init__(self, forward_func, power: int):
        self.forward_func = forward_func
        self.power = int(power)

    def attribute(self, inputs, baselines=None, target=0, n_steps=32):
        if baselines is None:
            baselines = torch.zeros_like(inputs)
        alphas, weights = packed_nodes(n_steps, self.power)
        shape = (-1,) + (1,) * inputs.dim()
        alphas = torch.as_tensor(alphas, dtype=inputs.dtype, device=inputs.device).reshape(shape)
        weights = torch.as_tensor(weights, dtype=inputs.dtype, device=inputs.device).reshape(shape)
        delta = (inputs - baselines).detach()
        points = (baselines.detach().unsqueeze(0) + alphas * delta.unsqueeze(0))
        points = points.reshape((-1,) + tuple(inputs.shape[1:])).requires_grad_(True)
        with torch.enable_grad():
            output = self.forward_func(points)[:, target]
            gradients, = torch.autograd.grad(output.sum(), points)
        gradients = gradients.reshape((alphas.shape[0],) + tuple(inputs.shape))
        return (weights * gradients).sum(dim=0) * delta


def stratified_indices(labels, seed=0):
    """One index per class, ascending by class: the first of a seeded shuffle with that label."""
    labels = np.asarray(labels).reshape(-1)
    order = np.random.default_rng(seed).permutation(len(labels))
    return [int(order[np.argmax(labels[order] == c)]) for c in np.unique(labels)]


def saliency_settings(n_steps, attribution_mode, eg_samples, eg_baseline_offset=0, share_attributions=False,
                      ig_reference=None):
    """Everything a cached saliency map depends on besides the model and the images; kept
    next to each map (maps/<split>_saliency_raw_meta.json) so a cache made under other
    settings -- in particular every map from before the NGTDM presence gate and packed IG
    of 2026-10-04, which has no meta file -- is refused instead of silently reused.
    ``eg_baseline_offset`` is recorded only when it is not 0, so every map made before the
    option existed (all at offset 0) keeps its meta valid; ``share_attributions`` likewise
    only when on, and ``ig_reference`` only when the reference is not a pool image."""
    settings = {'ig_rule': config.ig_rule,
                'ig_packed_power': int(config.ig_packed_power) if config.ig_rule == 'packed' else None,
                'ngtdm_presence_tau': float(ngtdm.PRESENCE_TAU),
                'n_steps': int(n_steps), 'attribution_mode': attribution_mode,
                'eg_samples': int(eg_samples)}
    if int(eg_baseline_offset):
        settings['eg_baseline_offset'] = int(eg_baseline_offset)
    if share_attributions:
        settings['share_attributions'] = True
    if ig_reference:
        settings['ig_reference'] = ig_reference
    # config.isolate_feature, recorded only when set: every earlier map attributed all features
    if config.isolate_feature is not None:
        settings['isolate_feature'] = isolate_stamp()
    # config.random_weights_seed, recorded only when set: every earlier map is a trained model's
    if config.random_weights_seed is not None:
        settings['random_weights_seed'] = int(config.random_weights_seed)
    return settings


def isolate_stamp():
    """config.isolate_feature as the saliency meta records it: None, an int index or 'rank1'."""
    value = config.isolate_feature
    return value if value is None or value == 'rank1' else int(value)


def saliency_meta_path(cache_path: str) -> str:
    """maps/train_saliency_raw.npy -> maps/train_saliency_raw_meta.json. One per map, so a
    regeneration interrupted between train and test cannot vouch for a stale test map."""
    return os.path.splitext(cache_path)[0] + '_meta.json'


def check_saliency_cache(cache_path: str, expected: dict = None):
    """Raise unless the saliency map cache at cache_path was written under ``expected``
    settings (or, with expected None, under the current ig_rule / power / NGTDM tau)."""
    meta_path = saliency_meta_path(cache_path)
    if not os.path.exists(meta_path):
        raise RuntimeError(
            f'{cache_path} has no {os.path.basename(meta_path)}: it predates the NGTDM '
            f'presence gate and packed IG (2026-10-04) and is stale. Regenerate it '
            f'(--step saliency --regenerate-saliency) or move it away.')
    with open(meta_path) as f:
        found = json.load(f)
    keys = expected.keys() if expected is not None else ('ig_rule', 'ig_packed_power', 'ngtdm_presence_tau')
    current = expected if expected is not None else saliency_settings(0, None, 0)
    mismatched = {k: (found.get(k), current[k]) for k in keys if found.get(k) != current[k]}
    # absent = offset 0 on both sides, so a map made at another reference is never reused
    if expected is not None and found.get('eg_baseline_offset', 0) != expected.get('eg_baseline_offset', 0):
        mismatched['eg_baseline_offset'] = (found.get('eg_baseline_offset', 0), expected.get('eg_baseline_offset', 0))
    if expected is not None and found.get('share_attributions', False) != expected.get('share_attributions', False):
        mismatched['share_attributions'] = (found.get('share_attributions', False), expected.get('share_attributions', False))
    if expected is not None and found.get('ig_reference') != expected.get('ig_reference'):
        mismatched['ig_reference'] = (found.get('ig_reference'), expected.get('ig_reference'))
    # Checked with or without ``expected``: a map isolated to one feature must never pass for a
    # whole-model map, nor the reverse, whichever step reads it.
    wanted = expected.get('isolate_feature') if expected is not None else isolate_stamp()
    if found.get('isolate_feature') != wanted:
        mismatched['isolate_feature'] = (found.get('isolate_feature'), wanted)
    # Likewise a random-weight map (config.random_weights_seed) and a trained model's map.
    wanted = (expected.get('random_weights_seed') if expected is not None else
              None if config.random_weights_seed is None else int(config.random_weights_seed))
    if found.get('random_weights_seed') != wanted:
        mismatched['random_weights_seed'] = (found.get('random_weights_seed'), wanted)
    if mismatched:
        raise RuntimeError(f'{cache_path} was made under other saliency settings '
                           f'(found, current): {mismatched}. Regenerate it.')


class SaliencyMapGenerator:
    def __init__(self, model: torch.nn.Module, explanation_wrapper, feature_configs, device, mean, std,
                 attribution_mode: str = 'pairwise', eg_samples: int = 24, n_steps: int = 32,
                 eg_baseline_chunk: int = 4, eg_baseline_offset: int = 0, share_attributions: bool = False):
        self.model = model
        self.device = device
        self.radiomics_features_extractor = RadiomicsFeatureExtractor()
        self.wrapped_model = explanation_wrapper
        self.feature_configs = feature_configs
        # Training mean/std of the global features: the median activation threshold
        # (config.activation_median_threshold) un-standardises the training medians with
        # them.
        self.feature_mean = mean
        self.feature_std = std
        self.wrapped_mlp = RadiomicsMLPExplanationWrapper(model, feature_configs, mean, std).to(device)
        self.integrated_gradients = IntegratedGradients(self.wrapped_mlp)
        self.class_model_integrated_gradients = IntegratedGradients(self.model)
        # Multi-class attribution: attribute a per-example logit margin instead of a
        # raw class probability, and use an Expected-Gradients baseline (averaged IG
        # over a pool of real training matrices) instead of the degenerate zero matrix.
        self.attribution_mode = attribution_mode
        self.eg_samples = eg_samples
        # First pool baseline used (review weakness 4, 2026-10-27): 0 = the first pool image,
        # as every reported map; other values test how much the map depends on the reference.
        self.eg_baseline_offset = int(eg_baseline_offset)
        # False: every pixel of a cell receives the cell's whole attribution (a membership
        # map, all reported maps). True: its share, so a cell's total on the map stays its
        # attribution (feature_extraction.share_attributions).
        self.share_attributions = bool(share_attributions)
        self.ig_reference = None    # 'stratified' after set_stratified_references; None = the pool
        self.default_n_steps = n_steps
        # Number of EG baselines whose Integrated Gradients are computed in a single
        # batched captum call. Larger values trade GPU memory for throughput; 1 falls
        # back to the original one-call-per-baseline loop.
        self.eg_baseline_chunk = max(1, int(eg_baseline_chunk))
        self.baseline_pool = None  # [P, D] vectorized training texture matrices
        self.margin_target = MultiClassIGTarget(self.wrapped_mlp, mode=attribution_mode).to(device)
        if config.ig_rule == 'packed':
            self.margin_integrated_gradients = PackedIntegratedGradients(
                self.margin_target, config.ig_packed_power)
        elif config.ig_rule == 'gausslegendre':
            self.margin_integrated_gradients = IntegratedGradients(self.margin_target)
        else:
            raise ValueError(f"unknown config.ig_rule {config.ig_rule!r}")
        self.vectorizer = RadiomicMatricesVectorizer(self.feature_configs)
        self.activation_extractors = {}
        self.profile_enabled = False
        self.profile_stats = {
            'texture_matrix_seconds': 0.0,
            'vectorize_seconds': 0.0,
            'integrated_gradients_seconds': 0.0,
            'map_projection_seconds': 0.0,
            'activation_ig_seconds': 0.0,
            'activation_extractor_seconds': 0.0,
            'saliency_images_processed': 0,
            'activation_images_processed': 0,
        }

    def set_baseline_pool(self, images, sample_size: int = 64, seed: int = 0):
        """Build the Expected-Gradients baseline pool from a sample of (training)
        images. Each baseline is a real, on-manifold texture-matrix vector, which
        avoids the singular ``M=0`` baseline (undefined normalized features) and
        removes single-baseline arbitrariness by averaging over many references."""
        rng = np.random.default_rng(seed)
        n = len(images)
        sample_size = min(sample_size, n)
        idx = rng.choice(n, size=sample_size, replace=False)
        mats = [get_texture_matrices(images[i], self.feature_configs) for i in idx]
        self.baseline_pool = self.vectorizer.transform_batch(mats).to(torch.float).to(self.device)
        return self.baseline_pool

    def set_stratified_references(self, images, labels):
        """Make one training image per class the IG references, averaged in every attribution."""
        chosen = stratified_indices(labels)
        mats = [get_texture_matrices(images[i], self.feature_configs) for i in chosen]
        self.baseline_pool = self.vectorizer.transform_batch(mats).to(torch.float).to(self.device)
        self.eg_samples = len(chosen)
        self.ig_reference = 'stratified'
        return chosen

    def _set_multiclass_targets(self, inputs, c_idx):
        """Configure the margin target with the predicted class ``c`` and, for
        pairwise mode, the runner-up competitor ``r = argmax_{j!=c} f_j`` computed
        from the actual input's logits."""
        device = inputs.device
        c_idx = torch.as_tensor(c_idx, dtype=torch.long, device=device).reshape(-1)
        # Called with the explained image's own matrices before every attribution, so this is
        # where an isolated feature's context (the image's other features) is fixed. With
        # 'rank1' the feature is the image's own RFAM rank 1 (rank_activation_features: IG of
        # the bare MLP over its standardised features, for this target).
        index = None
        if self.wrapped_mlp.isolate_feature == 'rank1':
            if inputs.shape[0] != 1:
                raise ValueError(f'isolate_feature needs one image per attribution batch; got {inputs.shape[0]}')
            with torch.no_grad():
                own = self.wrapped_mlp.standardised_features(inputs)
            index = self.rank_activation_features(own, int(c_idx[0]), [1])[0]
        self.wrapped_mlp.set_isolation_context(inputs, index)
        r_idx = None
        if self.attribution_mode == 'pairwise':
            with torch.no_grad():
                logits = self.wrapped_mlp(inputs)
            masked = logits.clone()
            masked[torch.arange(masked.shape[0], device=device), c_idx] = float('-inf')
            r_idx = masked.argmax(dim=1)
        self.margin_target.set_targets(c_idx, r_idx)
        return c_idx, r_idx

    def _sample_baseline_indices(self, k):
        # Deterministic fixed reference set (the pool was already a seeded random
        # sample). Keeping it fixed makes attributions reproducible and avoids
        # injecting sampling noise into the relativeInputStability metric.
        start = self.eg_baseline_offset
        if start + k > self.baseline_pool.shape[0]:
            raise ValueError(f'baseline offset {start} + {k} sample(s) exceeds the pool of '
                             f'{self.baseline_pool.shape[0]}')
        return torch.arange(start, start + k, device=self.baseline_pool.device)

    def _attribute_with_baselines(self, inputs, n_steps, baseline_indices):
        """Expected Gradients: average IG over the given pool baselines (targets
        must already be set on ``self.margin_target``).

        Baselines are processed in chunks of ``self.eg_baseline_chunk`` so several
        ``(input, baseline)`` pairs share one Integrated Gradients call. This is
        mathematically identical to attributing each baseline separately -- the model
        is strictly per-example, so a row's gradient is unaffected by the other rows
        in the batch -- but keeps the GPU far better utilised. ``chunk == 1`` reproduces
        the original per-baseline loop exactly. On CUDA OOM it retries with ``chunk=1``."""
        chunk = max(1, int(self.eg_baseline_chunk))
        try:
            return self._attribute_with_baselines_chunked(inputs, n_steps, baseline_indices, chunk)
        except RuntimeError as error:
            if chunk > 1 and 'out of memory' in str(error).lower():
                if self.device.type == 'cuda':
                    torch.cuda.empty_cache()
                print(f'EG baseline chunk={chunk} ran out of memory; retrying with chunk=1.')
                return self._attribute_with_baselines_chunked(inputs, n_steps, baseline_indices, 1)
            raise

    def _attribute_with_baselines_chunked(self, inputs, n_steps, baseline_indices, chunk):
        num_examples = inputs.shape[0]
        # The predicted class / competitor indices depend only on the input example,
        # so tile the per-example targets to match the [chunk * num_examples] batch.
        base_c = self.margin_target._c_idx
        base_r = self.margin_target._r_idx
        total = torch.zeros_like(inputs)
        num_baselines = len(baseline_indices)
        try:
            for start in range(0, num_baselines, chunk):
                chunk_indices = baseline_indices[start:start + chunk]
                k = len(chunk_indices)
                # Row p of the tiled batch pairs input (p % num_examples) with
                # baseline chunk_indices[p // num_examples].
                tiled_inputs = inputs.repeat(k, 1)
                tiled_baselines = self.baseline_pool[chunk_indices].repeat_interleave(num_examples, dim=0)
                self.margin_target.set_targets(
                    base_c.repeat(k),
                    None if base_r is None else base_r.repeat(k))
                attributions = self.margin_integrated_gradients.attribute(
                    tiled_inputs, baselines=tiled_baselines, target=0, n_steps=n_steps)
                total = total + attributions.reshape(k, num_examples, -1).sum(dim=0)
        finally:
            # Leave the caller's margin_target holding the untiled per-example targets.
            self.margin_target.set_targets(base_c, base_r)
        return total / float(num_baselines)

    def _attribute_batch(self, inputs, c_idx, n_steps):
        """Per-cell attributions for a batch using the configured multi-class target
        and an Expected-Gradients baseline. Falls back to a zero baseline if no
        pool was set (legacy behaviour)."""
        self._set_multiclass_targets(inputs, c_idx)
        if self.baseline_pool is None:
            return self.margin_integrated_gradients.attribute(inputs, target=0, n_steps=n_steps)
        return self._attribute_with_baselines(inputs, n_steps, self._sample_baseline_indices(self.eg_samples))

    def compute_completeness(self, images, targets, n_steps=None):
        """Per-image completeness of the attributions, one record per image.

        Completeness says ``sum(A) == g(x) - mean_b g(baseline_b)`` for the configured
        target scalar ``g``. Each record holds both sides and two errors: the relative
        error ``|sum(A) - reference| / (|reference| + eps)`` and the absolute one. The
        relative error explodes wherever the reference is close to zero, so a mean over
        images can be dominated by one such image; keeping every record lets the caller
        report robust statistics. A large error flags too few IG steps or a path crossing
        singular / epsilon-clamped feature regions."""
        n_steps = self.default_n_steps if n_steps is None else n_steps
        tvals = np.asarray(targets).reshape(-1)
        records = []
        for i, image in enumerate(images):
            mats = get_texture_matrices(image, self.feature_configs)
            x = self.vectorizer.transform(mats).to(torch.float).to(self.device)
            self._set_multiclass_targets(x, [int(tvals[i])])
            g_x = float(self.margin_target(x).item())
            if self.baseline_pool is None:
                attr = self.margin_integrated_gradients.attribute(x, target=0, n_steps=n_steps)
                g_base = float(self.margin_target(torch.zeros_like(x)).item())
            else:
                idx = self._sample_baseline_indices(self.eg_samples)
                attr = self._attribute_with_baselines(x, n_steps, idx)
                g_base = float(np.mean([self.margin_target(self.baseline_pool[b:b + 1]).item() for b in idx]))
            reference = g_x - g_base
            attribution_sum = float(attr.sum().item())
            records.append({
                'index': i,
                'target': int(tvals[i]),
                'g_input': g_x,
                'g_baseline': g_base,
                'reference': reference,
                'attribution_sum': attribution_sum,
                'absolute_error': abs(attribution_sum - reference),
                'relative_error': abs(attribution_sum - reference) / (abs(reference) + 1e-8),
                'attributions_finite': bool(torch.isfinite(attr).all().item()),
            })
        return records

    def set_profiling(self, enabled: bool):
        self.profile_enabled = enabled

    def reset_profile_stats(self):
        for key in self.profile_stats:
            self.profile_stats[key] = 0.0 if 'seconds' in key else 0

    def get_profile_stats(self):
        stats = dict(self.profile_stats)
        saliency_images = max(int(stats['saliency_images_processed']), 1)
        activation_images = max(int(stats['activation_images_processed']), 1)
        stats['saliency_seconds_per_image'] = (
            stats['texture_matrix_seconds'] +
            stats['vectorize_seconds'] +
            stats['integrated_gradients_seconds'] +
            stats['map_projection_seconds']
        ) / saliency_images
        stats['activation_seconds_per_image'] = (
            stats['activation_ig_seconds'] +
            stats['activation_extractor_seconds']
        ) / activation_images
        return stats

    def _sync_device(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    def _record_time(self, key: str, started_at: float):
        if not self.profile_enabled:
            return
        self._sync_device()
        self.profile_stats[key] += time.perf_counter() - started_at

    def _build_activation_extractor(self, method: str, feature_name: str, feature_settings):
        distance = feature_settings.get('distance', None)
        delta = feature_settings.get('delta', None)
        alpha = feature_settings.get('alpha', None)
        cache_key = (method, feature_name, distance, delta, alpha)
        if cache_key in self.activation_extractors:
            return self.activation_extractors[cache_key]

        extractor = RadiomicsFeatureExtractor()
        extractor.disableAllFeatures()
        # Update rather than replace: assigning a fresh dict drops every PyRadiomics
        # default (label, interpolator, force2D, ...) along with the ones being set here.
        extractor.settings.update({
            # Symmetric, matching the classifier's GLCM (radiomics_rs, FEATURE_VERSION 3), so
            # an RFAM maps the same feature definition the model was trained on. This is
            # also PyRadiomics' default; the one-directional matrix left MCC pinned at 1.
            'symmetricalGLCM': True,
            # See config for why these two are not left at their defaults; the short
            # version is that the default binning collapses every voxel-based texture
            # feature to a constant on 8-bit images.
            'binWidth': config.activation_bin_width,
            'kernelRadius': config.activation_kernel_radius,
        })
        if method == 'glrlm':
            # GLRLM's C matrix is sized by Nr = max(image.shape) (256, whole-image --
            # NOT the kernel window, which is why bounding kernelRadius alone does not
            # help) x Ng (~51 grey levels at binWidth 5) x angles x voxelBatch voxels
            # per call. voxelBatch defaults to -1 (every masked voxel processed in one
            # C call). raw_tuberculosis' mask covers ~98% of the frame (~64k voxels,
            # vs. a small segmented ROI for the other datasets), and that one call
            # segfaults deterministically (radiomics/glrlm.py _calculateMatrix, ppc64le
            # pyradiomics 3.0.1a1) -- reproduced with kernelRadius forced to 1, which
            # ruled out the window size. Capping voxelBatch chunks the C call instead.
            extractor.settings['voxelBatch'] = 500
        if distance is not None:
            extractor.settings['distances'] = [distance]
        if delta is not None:
            extractor.settings['distances'] = [delta]
        if alpha is not None:
            extractor.settings['gldm_a'] = alpha
        extractor.enableFeaturesByName(**{method: [feature_name]})
        self.activation_extractors[cache_key] = extractor
        return extractor

    def generate_saliency_maps(self, images: np.ndarray, targets, n_steps: int = None, batch_size: int = 4, **kwargs):
        results = []
        target_values = np.asarray(targets).reshape(-1)
        batch_size = max(1, int(batch_size))
        n_steps = self.default_n_steps if n_steps is None else n_steps

        for batch_start in range(0, len(images), batch_size):
            batch_end = min(batch_start + batch_size, len(images))
            batch_images = images[batch_start:batch_end]
            batch_targets = target_values[batch_start:batch_end].astype(int).tolist()

            texture_started_at = time.perf_counter()
            batch_texture_matrices = [
                get_texture_matrices(image, self.feature_configs)
                for image in batch_images
            ]
            self._record_time('texture_matrix_seconds', texture_started_at)

            vectorize_started_at = time.perf_counter()
            texture_matrices_vectorized = self.vectorizer.transform_batch(batch_texture_matrices).to(torch.float).to(self.device)
            self._record_time('vectorize_seconds', vectorize_started_at)

            ig_started_at = time.perf_counter()
            texture_properties_attributions = self._attribute_batch(
                texture_matrices_vectorized, batch_targets, n_steps)
            self._record_time('integrated_gradients_seconds', ig_started_at)

            mapping_started_at = time.perf_counter()
            attributed_matrices = self.vectorizer.inverse_transform(texture_properties_attributions)
            for local_index, image in enumerate(batch_images):
                result = []
                prepared_image = prepare_radiomics_rs_image(image)
                for matrix_index, (cfg, attributions_matrix) in enumerate(zip(self.feature_configs, attributed_matrices)):
                    try:
                        method, parameters = cfg
                        attribution_method = get_mapping_method(method, **parameters)
                        cell_attributions = attributions_matrix[local_index].detach().cpu().numpy()
                        if getattr(self, 'share_attributions', False):
                            cell_attributions = share_attributions(
                                method, cell_attributions, batch_texture_matrices[local_index][matrix_index],
                                prepared_image, **parameters)
                        att = attribution_method(
                            image=prepared_image,
                            attributions=prepare_radiomics_rs_attributions(cell_attributions))
                        # scale by the largest magnitude: dividing by max(att) flips the sign of a
                        # map whose values are all negative and inflates its negative part
                        att = att / (np.max(np.abs(att)) + sys.float_info.epsilon)
                        result.append(att)
                    except Exception as e:
                        print(
                            f'Error occured while processing attributions for {cfg[0]} matrix '
                            f'(image_shape={prepared_image.shape}, image_dtype={prepared_image.dtype}): {e}')
                if result:
                    results.append(np.sum(np.asarray(result), axis=0).astype('float32'))
                else:
                    results.append(np.zeros_like(prepared_image, dtype='float32'))
            self._record_time('map_projection_seconds', mapping_started_at)

            if self.profile_enabled:
                self.profile_stats['saliency_images_processed'] += len(batch_images)

        return np.asarray(results, dtype='float32')

    def generate_saliency_map(self, image: np.ndarray, target: int, **kwargs):
        try:
          return self.generate_saliency_maps(
              np.asarray([image]),
              np.asarray([target]),
              n_steps=kwargs.get('n_steps', None),
              batch_size=1)[0]
        except Exception as e:
          print(e)
          return np.zeros_like(image).astype('float32')

    def generate_activation_map(self, image: np.ndarray, image_global_features, medians, target: int,
                                top_features: int = 1, selections=None):
        """RFAMs of the features ``selections`` picks from this image's feature IG (see
        ``select_feature_indices``); by default the top ``top_features`` ranks, in order."""
        if selections is None:
            selections = range(1, top_features + 1)
        feature_indices = self.rank_activation_features(image_global_features, target, selections)
        return self.activation_maps_of(image, feature_indices, medians)

    def rank_activation_features(self, image_global_features, target: int, selections):
        """Global-feature indices of ``selections`` (ranks, 'neg', 'zero') from this image's
        feature IG: Integrated Gradients of the bare MLP over the standardised features, for
        the predicted class, config.activation_ig_steps steps."""
        activation_ig_started_at = time.perf_counter()
        feature_attr = self.class_model_integrated_gradients.attribute(
            image_global_features.reshape(1, -1).to(config.device),
            target=[target],
            n_steps=config.activation_ig_steps)
        self._record_time('activation_ig_seconds', activation_ig_started_at)
        return select_feature_indices(feature_attr, selections)

    def activation_maps_of(self, image: np.ndarray, feature_indices, medians):
        """(maps, names) of the RFAMs of global features ``feature_indices`` on ``image``. A
        sliding-window map without the median threshold depends on the image and the
        feature only, not on the model (engines/rfam_store.py relies on that)."""
        assert len(image.shape) == 2
        mask = (image > 0).astype('uint8')
        if np.unique(mask).shape[0] == 1:
            mask[0, 0] = 0
        feature_table = global_feature_table(self.feature_configs)
        sitk_image = sitk.GetImageFromArray(image)
        sitk_mask = sitk.GetImageFromArray(mask)
        placeholder = []  # np.empty((top_features, image.shape[0], image.shape[1]))
        feature_names = []
        for c_index, f_index in enumerate(feature_indices):
            int_idx = int(f_index)
            method, feature_name, feature_settings = feature_table[int_idx]
            complex_name = f'original_{method}_{feature_name}'
            extractor_started_at = time.perf_counter()
            if config.activation_method == 'vuong':
                placeholder.append(median_activation(
                    vuong_rfam.patch_feature_map(image, method, feature_name, feature_settings,
                                                 config.vuong_patch_size, config.vuong_min_roi_fraction,
                                                 device=self.device),
                    image, self._raw_training_median(medians, int_idx)))
            elif config.activation_backend == 'radiomics_rs':
                placeholder.append(voxel_features.feature_map(
                    image, method, feature_name, feature_settings, config.activation_bin_width,
                    config.activation_kernel_radius, device=self.device,
                    mcc_eigen_device=config.activation_mcc_eigen_device))
            else:
                extractor = self._build_activation_extractor(method, feature_name, feature_settings)
                features = extractor.execute(sitk_image, sitk_mask, voxelBased=True)
                feature_map = sitk.GetArrayFromImage(features[complex_name])
                placeholder.append(
                    _place_feature_map(feature_map, features[complex_name], image))
            self._record_time('activation_extractor_seconds', extractor_started_at)
            if config.activation_median_threshold and config.activation_method != 'vuong':
                placeholder[-1] = median_activation(
                    placeholder[-1], image, self._raw_training_median(medians, int_idx))
            feature_names.append(f'{method} {feature_name}')
        if self.profile_enabled:
            self.profile_stats['activation_images_processed'] += 1
        return placeholder, feature_names

    def vuong_patch_map(self, image: np.ndarray, feature_index):
        """Vuong's patch feature map of global feature ``feature_index`` before the median
        threshold, NaN outside the ROI (image > 0): what the RFAM store keeps, since it depends
        on the image and the feature only. ``median_activation(this, image, t)`` equals
        ``rfam_store.binarize(this, t)``, the binary map activation_maps_of returns for a
        split whose training threshold is t."""
        method, feature_name, feature_settings = global_feature_table(self.feature_configs)[int(feature_index)]
        raw = np.asarray(vuong_rfam.patch_feature_map(image, method, feature_name, feature_settings,
                                                      config.vuong_patch_size, config.vuong_min_roi_fraction,
                                                      device=self.device), dtype='float32')
        return np.where(image > 0, raw, np.nan).astype('float32')

    def activation_threshold(self, medians, feature_index):
        """The median activation threshold of feature ``feature_index`` for this split."""
        return self._raw_training_median(medians, feature_index)

    def _raw_training_median(self, medians, feature_index):
        """The training-cohort median of global feature ``feature_index`` in feature units.
        ``medians`` are medians of the standardised features ((x - mean) / std, std
        floored as in training), and the median commutes with that monotone map."""
        index = int(feature_index)
        median = float(torch.as_tensor(medians).reshape(-1)[index])
        mean = float(torch.as_tensor(self.feature_mean).reshape(-1)[index])
        std = float(torch.as_tensor(self.feature_std).reshape(-1)[index])
        return median * std + mean

    def compute_map_metrics(self, images: np.ndarray, maps: np.ndarray, labels: np.ndarray, explain_func):
        metrics = {
            'faithfulnessEstimate': [],
            'faithfulnessEstimateSpearman': [],
            'selectivity': [],
            'relativeInputStability': [],
            'sparseness': []
        }
        relative_input_stability = quantus.RelativeInputStability(
            nr_samples=2,
            perturb_func=rounded_gaussian_noise,
            perturb_func_kwargs=ris_noise_settings(),
        )
        sparseness = quantus.Sparseness()
        self.wrapped_model.eval()
        width, height = images.shape[1:]
        predict = model_predict(self.wrapped_model)

        for i in tqdm(range(images.shape[0])):
            # Faithfulness Estimate on the tissue mask (engines/faithfulness.py): 20 bands of
            # 5% of the tissue, highest attribution first, each set to black on its own.
            # It replaced quantus FaithfulnessCorrelation on 2026-11-08, which zeroed about
            # half the image per run at random, mixing positive and negative attributions.
            pearson, spearman = faithfulness_estimate(predict, images[i], maps[i], int(np.asarray(labels[i]).reshape(-1)[0]))
            metrics['faithfulnessEstimate'].append(pearson)
            metrics['faithfulnessEstimateSpearman'].append(spearman)
            # x_batch/a_batch are passed as (1, 1, width, height) -- a real channel axis --
            # because quantus's own shape handling reads shape[2:] and assumes a 4D
            # (batch, channel, H, W) layout. ExplanationWrapper.forward and the perturbation
            # callbacks squeeze this axis back out before feature extraction.
            metrics_list = [
                ('relativeInputStability', relative_input_stability),
                ('sparseness', sparseness)
            ]
            for metric_name, executor in metrics_list:
                try:
                    metric_value = executor(
                        self.wrapped_model,
                        x_batch=images[i].reshape(1, 1, width, height).astype('float64'),
                        y_batch=labels[i],
                        a_batch=maps[i].reshape(1, 1, width, height),
                        channel_first=True,
                        explain_func=explain_func if metric_name == 'relativeInputStability' else None)
                    metrics[metric_name].append(np.mean(metric_value))
                except AssertionError as error:
                    print(error)
                    metrics[metric_name].append(None)

        return metrics


def ris_noise_settings():
    """``rounded_gaussian_noise`` keywords for this run: config.ris_noise_sigma is in grey
    levels of a 256-level image, so with config.grey_levels = L < 256 (tissue values 1..L,
    preprocessing.quantise_grey_levels) it is scaled by L / 256 and the noise clipped to L."""
    levels = int(config.grey_levels)
    if levels >= 256:
        return {'sigma': float(config.ris_noise_sigma), 'top': 255}
    return {'sigma': float(config.ris_noise_sigma) * levels / 256, 'top': levels}


def rounded_gaussian_noise(arr, indices, sigma, top=255, **kwargs):
    """Relative Input Stability perturbation that survives 8-bit discretisation.

    Adds N(0, sigma) noise in grey levels, rounded to whole levels, to every tissue pixel
    (value > 0) and clips to [1, top] (255, or the top level of a quantised image:
    ris_noise_settings). Background pixels stay exactly 0: the tissue mask is
    derived from ``image > 0`` for RFAM extraction and ROAR selection, so letting noise
    lift background above 0 would change the mask rather than the image, and RIS would
    then measure that instead of input stability.

    quantus calls this with a flattened ``(batch, pixels)`` array and indices covering
    every pixel; ``indices`` and extra keywords (quantus passes ``upper_bound``) are
    accepted and ignored because the whole image is always perturbed.
    """
    noise = np.rint(np.random.normal(0.0, sigma, size=arr.shape))
    return np.where(arr > 0, np.clip(arr + noise, 1, top), arr)


FEATURE_SELECTIONS = ('neg', 'zero')


def select_feature_indices(feature_attr, selections):
    """Global-feature indices an RFAM is built from, one per entry of ``selections``, from
    one image's feature attribution ``feature_attr`` (shape (1, F)):

        r (int)  rank r of the descending attribution order (1 = most positive)
        'neg'    the most negatively attributed feature
        'zero'   the least valuable one: smallest |attribution|

    The ranks use exactly the argsort the maps of ranks 1-3 were always built with. Ties
    are not broken on purpose: on split 0 of four datasets no image had two features at
    the same |attribution| (no exact zeros at all), and argmin takes the first index."""
    attr = feature_attr.detach()
    order = None
    indices = []
    for selection in selections:
        if selection == 'neg':
            indices.append(int(torch.argmin(attr[0])))
        elif selection == 'zero':
            indices.append(int(torch.argmin(attr[0].abs())))
        else:
            if order is None:
                order = torch.argsort(attr, descending=True).cpu().numpy()[0]
            indices.append(int(order[int(selection) - 1]))
    return indices


def global_feature_table(feature_configs):
    """(method, feature name, config settings) of every index of the classifier's global
    feature vector: config k's high-order features, in layer order, after config k-1's.

    The settings were once laid out with ``get_feature_number`` -- the texture MATRIX size
    (65,536 for a GLCM) instead of the number of features -- so every index fell in the
    first config's block and every RFAM was built with config 0's settings (GLCM angle 0,
    distance 1): GLCM features of the distance-2/3 configs were mapped at distance 1 and
    GLDM/NGTDM features got no alpha/delta at all (PyRadiomics then used its defaults,
    distance 1 and alpha 0)."""
    table = []
    for method, settings in feature_configs:
        names = get_method_features_list(method)
        assert len(names) == get_high_order_feature_number(method)
        table.extend((method, names[column], settings) for column in range(len(names)))
    return table


def median_activation(feature_map, image, threshold):
    """Vuong et al.'s binary activation (Front. Oncol. 2020, doi:10.3389/fonc.2020.578895):
    a ROI pixel is activated (1) when its local feature value is larger than the training
    cohort's median of the global feature, otherwise 0; undefined (NaN) values and pixels
    outside the ROI are 0.

    The comparison is only meaningful when the local and global values are on one scale.
    Here they often are not: the classifier's global features use 256 raw grey levels over
    the whole image, the maps binWidth-discretised levels in a small kernel, so level- and
    size-dependent features (JointAverage, Contrast, entropies, Coarseness, ...) fall
    entirely on one side of the threshold and the map comes out constant.
    """
    roi = image > 0
    activated = np.nan_to_num(feature_map, nan=-np.inf) > threshold
    return (activated & roi).astype('float32')


def _place_feature_map(feature_map, feature_image, image):
    """Paste a cropped PyRadiomics voxel map back onto the full image frame.

    Voxel-based extraction returns a map cropped to the mask's bounding box grown by the
    kernel radius, so it has to be placed at the offset the extractor actually used. That
    offset is recorded as the result image's origin, and spacing is 1 because the inputs
    are built from plain arrays, so the origin is directly an index offset.

    Deriving the offset from the mask instead -- as this previously did, taking the first
    masked row/column minus one -- is a guess that happens to agree only when the kernel
    radius is 1. At radius 3 it placed the map two pixels off, and where the bounding box
    reached the frame edge the paste overflowed and raised. Attribution that is silently
    shifted against the pixels it describes is worse than one that fails, so this reads
    the offset rather than reconstructing it.
    """
    if feature_map.shape == image.shape:
        return feature_map.astype('float32')
    # GetOrigin is (x, y) == (column, row).
    origin = feature_image.GetOrigin()
    col0 = max(0, min(int(round(origin[0])), image.shape[1]))
    row0 = max(0, min(int(round(origin[1])), image.shape[0]))
    rows = min(feature_map.shape[0], image.shape[0] - row0)
    cols = min(feature_map.shape[1], image.shape[1] - col0)
    padded = np.zeros(image.shape, dtype='float32')
    padded[row0:row0 + rows, col0:col0 + cols] = feature_map[:rows, :cols]
    return padded


def generate_and_cache_saliency_maps(images, predicted_labels, saliency_map_generator: SaliencyMapGenerator,
                                      cache_path, description="Saliency maps", **kwargs):
    """
    Generate saliency maps for given indices with caching support.

    Args:
        images: Images to generate saliency maps for
        predicted_labels: Predicted labels for the images
        saliency_map_generator: SaliencyMapGenerator instance
        cache_path: Path to cache file (.npy)
        description: Description for progress bar
        **kwargs: Additional arguments to pass to generate_saliency_map

    Returns:
        Array of saliency maps
    """
    batch_size = max(1, int(kwargs.get('saliency_batch_size', 4)))
    n_steps = int(kwargs.get('saliency_n_steps', 32))
    settings = saliency_settings(n_steps, saliency_map_generator.attribution_mode,
                                 saliency_map_generator.eg_samples,
                                 getattr(saliency_map_generator, 'eg_baseline_offset', 0),
                                 getattr(saliency_map_generator, 'share_attributions', False),
                                 getattr(saliency_map_generator, 'ig_reference', None))
    # --regenerate-saliency ignores an existing cache and overwrites it, e.g. after a fix
    # to the attribution path that leaves the base model valid. A cache made under other
    # settings (saliency_meta.json) is refused rather than reused.
    if os.path.exists(cache_path) and not kwargs.get('regenerate_saliency', False):
        check_saliency_cache(cache_path, settings)
        return np.load(cache_path)

    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    saliency_maps = []
    for batch_start in tqdm(range(0, len(images), batch_size), desc=description):
        batch_end = min(batch_start + batch_size, len(images))
        saliency_maps.append(saliency_map_generator.generate_saliency_maps(
            images[batch_start:batch_end],
            predicted_labels[batch_start:batch_end],
            n_steps=n_steps,
            batch_size=batch_size))
    saliency_maps = np.concatenate(saliency_maps, axis=0) if saliency_maps else np.empty(images.shape, dtype='float32')
    np.save(cache_path, saliency_maps)
    with open(saliency_meta_path(cache_path), 'w') as f:
        json.dump(settings, f, indent=2)
    return saliency_maps
