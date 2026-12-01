"""feature_extraction.share_attributions: a cell's total on the map is its attribution."""
import math
import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from radiomics_saliency.engines import saliency_engine
from radiomics_saliency.engines.saliency_engine import check_saliency_cache, saliency_settings
from radiomics_saliency.feature_extraction import (cell_handouts, get_mapping_method, get_matrix_func_by_method,
                                                   share_attributions)

from experiments.common import shared_test_maps as shared  # noqa: E402

PARAMETERS = {'glcm': dict(angle=0, distance=1, omit_zeros=True), 'glrlm': dict(omit_zeros=True),
              'glszm': dict(omit_zeros=True, max_size=8), 'gldm': dict(alpha=0, delta=1, omit_zeros=True),
              'ngtdm': dict(delta=1, omit_zeros=True)}


def image_with_plateau(zeros=False):
    """Noise plus a flat block, so GLSZM has a zone larger than its last column."""
    image = np.random.default_rng(0).integers(1, 7, size=(24, 24)).astype('uint8')
    image[4:12, 4:14] = 3
    if zeros:
        image[:3, :5] = 0
    return image


def cell_values(method, image):
    parameters = PARAMETERS[method]
    x = np.ascontiguousarray(get_matrix_func_by_method(method, **parameters)(image).astype('float32'))
    a = np.random.default_rng(1).uniform(-2, 2, size=x.shape).astype('float32')
    a[cell_handouts(method, x, image, **{k: v for k, v in parameters.items() if k != 'max_size'}) == 0] = 0
    return x, a, {k: v for k, v in parameters.items()}


@pytest.mark.parametrize('zeros', [False, True])
@pytest.mark.parametrize('method', sorted(PARAMETERS))
def test_the_map_sums_to_the_cell_attributions(method, zeros):
    image = image_with_plateau(zeros)
    x, a, parameters = cell_values(method, image)
    project = get_mapping_method(method, **parameters)
    kept = project(image=image, attributions=np.ascontiguousarray(share_attributions(method, a, x, image, **parameters)))
    assert math.isclose(float(kept.sum()), float(a.sum()), rel_tol=1e-3, abs_tol=1e-3)


def test_glszm_oversized_zones_are_counted_from_the_image():
    image = image_with_plateau()
    x, _, parameters = cell_values('glszm', image)
    assert x.shape[1] == 8
    assert cell_handouts('glszm', x, image, **parameters)[3, -1] >= 80    # the 8 x 10 block, in column 8


def test_the_whole_cell_is_handed_out_many_times_without_sharing():
    image = image_with_plateau()
    x, _, parameters = cell_values('glcm', image)
    a = np.where(x > 0, 1, 0).astype('float32')
    project = get_mapping_method('glcm', **parameters)
    assert project(image=image, attributions=a).sum() > 5 * a.sum()


def test_absent_cells_stay_zero():
    image = image_with_plateau()
    x, _, parameters = cell_values('gldm', image)
    out = share_attributions('gldm', np.ones_like(x), x, image, **parameters)
    assert (out[x == 0] == 0).all() and (out[x > 0] > 0).all()


def test_settings_record_sharing_only_when_on():
    assert 'share_attributions' not in saliency_settings(32, 'logit', 1)
    assert saliency_settings(32, 'logit', 1, 0, True)['share_attributions'] is True


def test_a_map_is_refused_under_the_other_sharing_setting(tmp_path):
    cache = tmp_path / 'test_saliency_raw.npy'
    meta = tmp_path / 'test_saliency_raw_meta.json'
    cache.write_bytes(b'')
    meta.write_text(json.dumps(saliency_settings(32, 'logit', 1)))
    check_saliency_cache(str(cache), saliency_settings(32, 'logit', 1))
    with pytest.raises(RuntimeError, match='share_attributions'):
        check_saliency_cache(str(cache), saliency_settings(32, 'logit', 1, 0, True))
    meta.write_text(json.dumps(saliency_settings(32, 'logit', 1, 0, True)))
    with pytest.raises(RuntimeError, match='share_attributions'):
        check_saliency_cache(str(cache), saliency_settings(32, 'logit', 1))


def test_generator_is_off_by_default():
    assert saliency_engine.SaliencyMapGenerator.__init__.__defaults__[-1] is False


def test_stratified_references_are_one_training_image_per_class(monkeypatch):
    class Vectorizer:
        def transform_batch(self, matrices):
            return torch.tensor(matrices, dtype=torch.float64)

    generator = SimpleNamespace(feature_configs=None, vectorizer=Vectorizer(), device='cpu', eg_samples=1)
    monkeypatch.setattr('radiomics_saliency.feature_extraction.get_texture_matrices', lambda image, configs: [float(image)])
    labels = np.array([2, 0, 1, 0, 2, 1, 1, 0])
    images = np.arange(len(labels))
    chosen = shared.use_stratified_references(generator, images, labels)
    assert sorted(labels[chosen]) == [0, 1, 2] and generator.eg_samples == 3
    assert generator.baseline_pool.dtype == torch.float32
    assert generator.baseline_pool.reshape(-1).tolist() == [float(i) for i in chosen]


def test_train_and_dev_maps_must_use_the_references_of_the_test_map(tmp_path):
    (tmp_path / 'test_saliency_raw_meta.json').write_text(json.dumps({'stratified_references': [3, 1]}))
    path = str(tmp_path / 'train_saliency_raw.npy')
    shared.check_same_references(path, {'stratified_references': [3, 1]})
    with pytest.raises(SystemExit):
        shared.check_same_references(path, {'stratified_references': [1, 3]})
    with pytest.raises(SystemExit):
        shared.check_same_references(path, {})


def test_progress_keeps_the_images_their_order_and_the_batches():
    seen = []

    def generate(images, labels, n_steps, batch_size):
        seen.append((list(images), list(labels), n_steps, batch_size))
        return np.asarray(images, dtype='float32')[:, None, None] * np.ones((1, 2, 2), dtype='float32')

    generator = SimpleNamespace(generate_saliency_maps=generate)
    maps = shared.generate_with_progress(generator, np.arange(5), np.arange(5) + 10, 32, 2, 'test')
    assert maps.shape == (5, 2, 2) and maps[:, 0, 0].tolist() == [0, 1, 2, 3, 4]
    assert seen == [([0, 1], [10, 11], 32, 2), ([2, 3], [12, 13], 32, 2), ([4], [14], 32, 2)]


def test_output_keeps_the_layout_of_the_reported_maps():
    cache = os.path.join('home', 'results_x_logit', 'x_logit', '7', 'maps', 'test_saliency_raw.npy')
    assert shared.output_path('out', cache) == os.path.join('out', 'results_x_logit', 'x_logit', '7', 'maps',
                                                            'test_saliency_raw.npy')
