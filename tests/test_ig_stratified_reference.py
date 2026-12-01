"""--ig-baseline stratified, --srfamap-metrics-only and the pipeline keys "tree" and "srfamap_metrics"
(stratified shared study, 2026-11-06)."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from radiomics_saliency.engines import saliency_engine
from radiomics_saliency.engines.saliency_engine import SaliencyMapGenerator, saliency_settings, stratified_indices
from radiomics_saliency.steps import metrics, saliency

from experiments.common import pipeline  # noqa: E402


def test_stratified_indices_take_one_image_per_class_in_class_order():
    labels = np.array([[1], [0], [2], [1], [0], [2], [2]])
    chosen = stratified_indices(labels)
    assert labels.reshape(-1)[chosen].tolist() == [0, 1, 2] and chosen == stratified_indices(labels)


def test_the_pilot_and_shared_maps_scripts_pick_the_same_images():
    from experiments.common import shared_test_maps
    assert shared_test_maps.stratified_indices is stratified_indices


def test_set_stratified_references_makes_those_images_the_pool(monkeypatch):
    monkeypatch.setattr(saliency_engine, 'get_texture_matrices', lambda image, configs: int(image[0, 0]))
    vectorizer = SimpleNamespace(transform_batch=lambda mats: torch.tensor(mats))
    generator = SimpleNamespace(feature_configs=None, vectorizer=vectorizer, device='cpu', eg_samples=1)
    images = np.arange(6)[:, None, None] * np.ones((1, 2, 2), dtype=int)
    labels = np.array([0, 1, 0, 1, 1, 0])
    chosen = SaliencyMapGenerator.set_stratified_references(generator, images, labels)
    assert generator.baseline_pool.tolist() == chosen and len(chosen) == 2
    assert generator.eg_samples == 2 and generator.ig_reference == 'stratified'


def test_reference_is_recorded_only_when_stratified_and_a_cache_of_the_other_kind_is_refused(tmp_path):
    assert 'ig_reference' not in saliency_settings(32, 'logit', 2)
    stratified = saliency_settings(32, 'logit', 2, ig_reference='stratified')
    assert stratified['ig_reference'] == 'stratified'
    cache = tmp_path / 'test_saliency_raw.npy'
    cache.write_bytes(b'')
    meta = saliency_engine.saliency_meta_path(str(cache))
    json.dump(stratified, open(meta, 'w'))
    saliency_engine.check_saliency_cache(str(cache), stratified)
    with pytest.raises(RuntimeError):
        saliency_engine.check_saliency_cache(str(cache), saliency_settings(32, 'logit', 2))
    json.dump(saliency_settings(32, 'logit', 2), open(meta, 'w'))
    with pytest.raises(RuntimeError):
        saliency_engine.check_saliency_cache(str(cache), stratified)


def test_build_generator_uses_the_training_labels_and_never_the_pool(monkeypatch):
    calls = []

    class Generator:
        def __init__(self, *args, **kwargs):
            pass

        def set_baseline_pool(self, *args, **kwargs):
            calls.append('pool')

        def set_stratified_references(self, images, labels):
            calls.append(('stratified', labels))
            return [0]

        def set_profiling(self, *args):
            pass

        def reset_profile_stats(self):
            pass

    monkeypatch.setattr(saliency, 'SaliencyMapGenerator', Generator)
    monkeypatch.setattr(saliency, 'ExplanationWrapper', lambda *args: None)
    saliency.build_generator(None, None, None, None, 'cpu', np.zeros((2, 4, 4)), computes_attributions=True,
                             labels_train='labels', ig_baseline='stratified')
    assert calls == [('stratified', 'labels')]


def test_srfamap_metrics_write_the_smm_columns_for_the_predicted_class(tmp_path):
    seen = {}

    def compute(images, maps, targets, explainer):
        seen['targets'] = targets
        return {'faithfulnessEstimate': [0.1, 0.2], 'faithfulnessEstimateSpearman': [0.15, 0.25],
                'sparseness': [0.3, 0.4], 'relativeInputStability': [5, 6]}

    generator = SimpleNamespace(compute_map_metrics=compute)
    metrics.run_srfamap(np.zeros((2, 4, 4)), [7, 9], np.zeros((2, 4, 4)), np.array([1, 0]), generator, str(tmp_path))
    table = pd.read_csv(tmp_path / 'faithfulness_smm.csv', sep=';', index_col=0)
    assert list(table.columns) == ['ImageId', 'SMM_FaithfulnessEstimate', 'SMM_FaithfulnessEstimateSpearman',
                                   'SMM_Sparseness', 'SMM_RelativeInputStability']
    assert table.SMM_FaithfulnessEstimateSpearman.tolist() == [0.15, 0.25]
    assert table.ImageId.tolist() == [7, 9] and table.SMM_RelativeInputStability.tolist() == [5, 6]
    assert seen['targets'].tolist() == [[1], [0]]


def study(**kw):
    return dict({'name': 'x_strat', 'tree': 'x_logit', 'dn': 'x', 'out': '/tmp/strat', 'stages': ['main'],
                 'splits': [0], 'rfam': False, 'metrics': False, 'srfamap_metrics': True,
                 'variants': [{'tag': 'rs_bw1_r3', 'args': ''}],
                 'full_positive': {'strategies': ['postop', 'random-control', 'least-attributed'],
                                   'rfam_variants': [], 'metrics': False, 'roar': True}}, **kw)


def test_a_study_entry_is_the_full_srfamap_grid_and_its_metrics_without_rfam():
    jobs = pipeline.build_jobs(study(), {})
    conds = [j.name for j in jobs if j.kind == 'cond']
    assert len(conds) == 2 * 4 * 5 + 2 * 3 and not any('rfam' in c or 'occ' in c for c in conds)
    assert [j.name for j in jobs if j.kind == 'maps'] == []
    (m,) = [j for j in jobs if j.kind == 'metrics']
    assert m.name == 'metrics_smm' and m.after == ('base',)
    assert m.args == ['--step', 'metrics', '--srfamap-metrics-only']


def test_tree_names_the_folder_and_defaults_to_the_entry():
    assert pipeline.split_dir(study(), 3).endswith('/strat/x_logit/3')
    entry = study()
    del entry['tree']
    assert pipeline.split_dir(entry, 3).endswith('/strat/x_strat/3')


def test_entries_without_the_new_keys_build_the_same_jobs():
    entry = {'name': 'x', 'dn': 'x', 'out': '/tmp/x', 'stages': ['main'], 'splits': [0],
             'variants': [{'tag': 'rs_bw1_r3', 'args': ''}]}
    assert not any(j.name == 'metrics_smm' for j in pipeline.build_jobs(entry, {}))
