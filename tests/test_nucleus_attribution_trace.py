"""experiments/diagnostics/nucleus_attribution_trace.py: 'conserved' cell attributions keep each cell's total on the map."""
import math

import numpy as np
import pytest
import radiomics_rs as r

from experiments.diagnostics import nucleus_attribution_trace as trace

IMAGE = np.random.default_rng(0).integers(1, 6, size=(24, 24)).astype('uint8')
CASES = {
    'glcm': (lambda: r.glcm(IMAGE, angle=0, distance=1, omit_zeros=True),
             lambda a: r.glcm_saliency_map(image=IMAGE, attributions=a, angle=0, distance=1, omit_zeros=True)),
    'glrlm': (lambda: r.glrlm(IMAGE, omit_zeros=True), lambda a: r.glrlm_saliency_map(image=IMAGE, attributions=a, omit_zeros=True)),
    'gldm': (lambda: r.gldm(IMAGE, alpha=0, delta=1, omit_zeros=True),
             lambda a: r.gldm_saliency_map(image=IMAGE, attributions=a, alpha=0, delta=1, omit_zeros=True)),
}


@pytest.mark.parametrize('method', sorted(CASES))
def test_conserved_attributions_keep_the_cell_totals_and_the_raw_ones_do_not(method):
    build, project = CASES[method]
    x = np.ascontiguousarray(build().astype('float32'))
    a = np.where(x > 0, np.random.default_rng(1).uniform(1, 2, size=x.shape), 0).astype('float32')
    total = float(a.sum())
    if method == 'glcm':     # the projection credits both pixels and both (v1, v2), (v2, v1) cells
        a = np.ascontiguousarray(np.triu(a) + np.triu(a, 1).T).astype('float32')
        total = float(a.sum())
    kept = float(project(np.ascontiguousarray(trace.conserved(method, a, x))).sum())
    raw = float(project(a).sum())
    assert raw > 2 * kept
    assert math.isclose(kept / total, 2 if method == 'glcm' else 1, rel_tol=0.15)


def test_multiplicity_is_zero_for_cells_absent_from_the_image():
    x = np.array([[0, 2], [3, 0]], dtype='float32')
    assert trace.multiplicity('glrlm', x).tolist() == [[0, 4], [3, 0]]
    assert (trace.conserved('glrlm', np.ones_like(x), x)[x == 0] == 0).all()
