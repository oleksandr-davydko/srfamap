"""experiments/diagnostics/eg_occlusion_pilot.py: scoring two map settings against the same occlusion maps."""
import math

import numpy as np

from experiments.diagnostics import eg_occlusion_pilot as pilot


def occlusion_like(n=4, size=21, patch=7, seed=0):
    """Constant per patch, as occlusion maps are, with no flush patch at this size."""
    rng = np.random.default_rng(seed)
    return np.kron(rng.normal(size=(n, size // patch, size // patch)), np.ones((1, patch, patch))).astype('float32')


def test_score_a_map_equal_to_the_occlusion_map_agrees_fully():
    occ = occlusion_like()
    rows = pilot.score(occ, occ * 2, 7, 'a')
    assert len(rows) == 4 and all(r['setting'] == 'a' for r in rows)
    assert all(math.isclose(r['pearson'], 1) and r['sign_agreement'] == 1 for r in rows)


def test_means_are_per_setting_and_ignore_missing_values():
    rows = [{'setting': 'a', 'image': i, **dict.fromkeys(pilot.METRICS, v)} for i, v in enumerate((1.0, 3.0, math.nan))]
    m = pilot.means(rows)['a']['pearson']
    assert m['mean'] == 2 and m['n'] == 2 and math.isclose(m['sd'], math.sqrt(2))


def test_paired_pearson_compares_the_same_images():
    rows = ([{'setting': 'eg1', 'image': i, 'pearson': v} for i, v in enumerate((0.1, 0.2, 0.3))]
            + [{'setting': 'eg8', 'image': i, 'pearson': v} for i, v in enumerate((0.3, 0.1, math.nan))])
    change = pilot.paired_pearson(rows, 'eg1', 'eg8')
    assert math.isclose(change['mean'], 0.05) and change['improved'] == 1 and change['n'] == 2


def test_stratified_indices_take_one_image_of_each_class_reproducibly():
    labels = np.array([[2], [0], [1], [0], [2], [1], [1], [0]])
    chosen = pilot.stratified_indices(labels)
    assert labels.reshape(-1)[chosen].tolist() == [0, 1, 2]
    assert chosen == pilot.stratified_indices(labels)
