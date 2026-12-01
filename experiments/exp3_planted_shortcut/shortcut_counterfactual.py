"""Counterfactual test for a liver_masked shortcut model (split 0): does the trained model need
the glyphs? The saved base model predicts on edited copies of the test images. Each condition
is a ``marks`` dict for plant_shortcut (label -> glyph planted, at each image's own window, on
the unplanted liver_masked image; labels not in it stay unmarked):

  liver_masked_shortcut16 ("1" healthy, "2" fatty):
    planted {0:0, 1:1} (sanity: must reproduce test.json), no_glyph {}, drop_1 {1:1},
    drop_2 {0:0}, swap {0:1, 1:0}
  liver_masked_shortcut16fatty1 ("1" on fatty only):
    planted {1:0} (sanity), no_glyph {}, mark_all {0:0, 1:0} ("1" on healthy images too)

Features are computed exactly as in training (generate_features + the saved mean/std caches),
on CPU. Prints per-condition predictions by true class, the mean margin
(logit_fatty - logit_healthy) and the mean logits; writes counterfactual.json to the split dir.

    python -m experiments.exp3_planted_shortcut.shortcut_counterfactual liver_masked_shortcut16fatty1
"""
import json, os, sys
import numpy as np
import torch

from experiments import paths
from radiomics_saliency import config
config.device = torch.device('cpu')
config.mlp_hidden_size, config.mlp_hidden_layers = 128, 4          # pipeline.command() settings
from data.datasets import (load_dataset_with_heldout_test, load_liver_masked, plant_shortcut,
                           SHORTCUT_DATASETS, SHORTCUT_OUTSIDE, SHORTCUT_VALUE)
from radiomics_saliency.feature_extraction import generate_features
from radiomics_saliency.models import get_model
from radiomics_saliency.steps.features import build_extraction_parameters
from sklearn.metrics import matthews_corrcoef

CONDITIONS = {
    'liver_masked_shortcut16': {'planted': {0: 0, 1: 1}, 'no_glyph': {}, 'drop_1': {1: 1},
                                'drop_2': {0: 0}, 'swap': {0: 1, 1: 0}},
    'liver_masked_shortcut16fatty1': {'planted': {1: 0}, 'no_glyph': {}, 'mark_all': {0: 0, 1: 0}},
    'liver_masked_shortcut16fatty1out': {'planted': {1: 0}, 'no_glyph': {}, 'mark_all': {0: 0, 1: 0}},
}
entry = sys.argv[1]
dn = 'liver_fatty_' + entry.removeprefix('liver_')               # liver_masked_x -> liver_fatty_masked_x
glyph, _ = SHORTCUT_DATASETS[dn]
D = os.environ.get('SHORTCUT_RESULTS', os.path.join(paths.RESULTS, f'results_{entry}', entry, '0'))
DATA = os.environ.get('SHORTCUT_DATA', paths.DATA)
SPLIT = int(os.environ.get('SHORTCUT_SPLIT', 0))
_, _, planted, y, test_rows, _ = load_dataset_with_heldout_test(dn, DATA, SPLIT)
_, _, plain, y_plain, _, _ = load_dataset_with_heldout_test('liver_fatty_masked', DATA, SPLIT)
y = np.asarray(y).ravel()
assert (np.asarray(y_plain).ravel() == y).all() and (planted[planted != SHORTCUT_VALUE] ==
                                                    plain[planted != SHORTCUT_VALUE]).all(), \
    'planted and plain test sets are not the same images in the same order'

# plant_shortcut draws one window per image from a seeded generator, so the test images need
# their windows from the FULL dataset order: plant on all 550 and pick the test rows by the
# split's own test indices (6 liver frames are exact duplicates, so matching by content fails).
full, full_labels, _ = load_liver_masked(DATA)


def stamp(marks):
    return plant_shortcut(full, full_labels, glyph=glyph, marks=marks,
                          outside=dn in SHORTCUT_OUTSIDE)[0][test_rows]


images_by_condition = {name: stamp(marks) for name, marks in CONDITIONS[entry].items()}
assert (images_by_condition['planted'] == planted).all(), 're-planted test images differ from the trained ones'

m = torch.load(f'{D}/mean_cache.pt', map_location='cpu')
s = torch.load(f'{D}/std_cache.pt', map_location='cpu')
cached = torch.load(f'{D}/test_features_cache.pt', map_location='cpu')
model = get_model('mlp', config.device, m.shape[1], 2)
model.load_state_dict(torch.load(f'{D}/weights.pth', map_location='cpu'))
model.to(torch.float).eval()
params = build_extraction_parameters(planted.shape[1])

results = {}
for name, images in images_by_condition.items():
    feats = (generate_features(images, params, False) - m) / s
    if name == 'planted':
        print('planted features vs test_features_cache: max |diff|', (feats - cached).abs().max().item())
    with torch.no_grad():
        logits = model(feats.to(torch.float))
    pred = logits.argmax(1).numpy()
    margin = (logits[:, 1] - logits[:, 0]).numpy()
    results[name] = {
        'marks': {str(k): v for k, v in CONDITIONS[entry][name].items()},
        'mcc': float(matthews_corrcoef(y, pred)),
        'healthy_pred_fatty': int((pred[y == 0] == 1).sum()), 'n_healthy': int((y == 0).sum()),
        'fatty_pred_fatty': int((pred[y == 1] == 1).sum()), 'n_fatty': int((y == 1).sum()),
        'margin_healthy': float(margin[y == 0].mean()), 'margin_fatty': float(margin[y == 1].mean()),
        # mean [logit_healthy, logit_fatty] per true class: SRFAMap attributes the predicted
        # class's own logit (--attribution-mode logit), not the margin
        'logits_healthy': logits[y == 0].mean(0).tolist(), 'logits_fatty': logits[y == 1].mean(0).tolist(),
    }
    r = results[name]
    print(f'{name:9s} MCC {r["mcc"]:+.3f} | healthy -> fatty {r["healthy_pred_fatty"]}/{r["n_healthy"]}'
          f' | fatty -> fatty {r["fatty_pred_fatty"]}/{r["n_fatty"]}'
          f' | margin (fatty-healthy) healthy {r["margin_healthy"]:+.2f} fatty {r["margin_fatty"]:+.2f}'
          f' | logits [h, f] healthy imgs {np.round(r["logits_healthy"], 2)} fatty imgs {np.round(r["logits_fatty"], 2)}',
          flush=True)
json.dump(results, open(f'{D}/counterfactual.json', 'w'), indent=1)
