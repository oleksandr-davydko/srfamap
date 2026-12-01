"""Sanity check of --isolate-feature rank1 on real maps (2026-11-11): for each test image, the
IG cell attributions of every texture matrix other than the one holding the image's rank-1
feature must be exactly 0. In particular, for a GLCM feature the other four GLCM matrices of the
band (other angles/distances) must be 0. Also checks that the per-config projection reproduces
the saved isolated test map.

The generator is built as the pipeline builds it (driver -> steps.saliency.build_generator):
the base model, training mean/sd, the 64-image pool from the split's training images (seed 0),
reference pool[0], logit mode, 32 steps. Writes single_feature_results/sanity_isolation.csv and
prints a summary.

    python -m experiments.exp7_single_feature.isolate_feature_sanity [gpu] [n_images]
    python -m experiments.exp7_single_feature.isolate_feature_sanity [gpu] --per-config

--per-config checks every one of the 14 matrices once: for each, the first test image whose
rank-1 feature lies in it; a matrix that is no test image's rank 1 (NGTDM on liver_masked
split 0) is checked on test image 0 with the isolation forced to that matrix's feature of
largest feature IG for that image (a forced case's map is not compared with the saved one).
Writes sanity_isolation_per_config.csv.
"""
import sys, time
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from experiments.paths import DATA, RESULTS
from radiomics_saliency import config                                   # noqa: E402
GPU = int(sys.argv[1]) if len(sys.argv) > 1 else 0
PER_CONFIG = len(sys.argv) > 2 and sys.argv[2] == '--per-config'
N = 90 if PER_CONFIG or len(sys.argv) <= 2 else int(sys.argv[2])
config.device = torch.device(f'cuda:{GPU}' if torch.cuda.is_available() else 'cpu')
config.mlp_hidden_size, config.mlp_hidden_layers = 128, 4
config.isolate_feature = 'rank1'
from data.datasets import load_dataset_with_heldout_test                # noqa: E402
from radiomics_saliency.engines.saliency_engine import global_feature_table  # noqa: E402
from radiomics_saliency.feature_extraction import (get_high_order_feature_number, get_mapping_method,  # noqa: E402
                                                   get_texture_matrices, prepare_radiomics_rs_attributions,
                                                   prepare_radiomics_rs_image)
from radiomics_saliency.models import get_model                         # noqa: E402
from radiomics_saliency.steps.features import build_extraction_parameters  # noqa: E402
from radiomics_saliency.steps.saliency import build_generator           # noqa: E402

ROOT = f'{RESULTS}/single_feature_results'
D = f'{ROOT}/base/results_liver_masked_logit/liver_masked_logit/0'
ISO = f'{ROOT}/results_liver_masked_logit_iso_rank1/liver_masked_logit/0'
images, labels, test_images, test_labels, _, groups = load_dataset_with_heldout_test(
    'liver_fatty_masked', DATA, 0)
config.image_max_width = images.shape[1]
flat = np.asarray(labels).reshape(-1)
unique_groups, first_seen = np.unique(groups, return_index=True)
_, dev_groups = train_test_split(unique_groups, test_size=15 / 85, random_state=0, stratify=flat[first_seen])
train_rows = np.arange(len(flat))[~np.isin(groups, dev_groups)]

device = config.device
m = torch.load(f'{D}/mean_cache.pt', map_location=device)
s = torch.load(f'{D}/std_cache.pt', map_location=device)
model = get_model('mlp', device, m.shape[1], 2)
model.load_state_dict(torch.load(f'{D}/weights.pth', map_location=device))
model.to(device).to(torch.float).eval()
configs = build_extraction_parameters(images.shape[1])
gen = build_generator(model, configs, m, s, device, images[train_rows], computes_attributions=True,
                      attribution_mode='logit', eg_samples=1, saliency_n_steps=32, eg_baseline_offset=0)
gen.set_profiling(False)
table = global_feature_table(configs)
starts = np.cumsum([0] + [get_high_order_feature_number(meth) for meth, _ in configs])
saved = np.load(f'{ISO}/maps/test_saliency_raw.npy')
test_features = torch.load(f'{D}/test_features_cache.pt', map_location=device).to(torch.float)
with torch.no_grad():
    predicted = model(test_features).argmax(1).cpu().numpy()

def config_of(k):
    return int(np.searchsorted(starts, k, side='right') - 1)


def feature_ig(i):
    c = int(predicted[i])
    return gen.class_model_integrated_gradients.attribute(
        test_features[i:i + 1], target=[c], n_steps=config.activation_ig_steps)[0].detach().cpu().numpy()


cases = [(i, None) for i in range(min(N, len(test_images)))]
if PER_CONFIG:
    first = {}
    for i in range(len(test_images)):
        j = config_of(int(np.argmax(feature_ig(i))))      # rank 1 = largest feature IG
        first.setdefault(j, i)
    cases = []
    for j in range(len(configs)):
        if j in first:
            cases.append((first[j], None))
        else:
            a = feature_ig(0)
            cases.append((0, int(starts[j] + np.argmax(a[starts[j]:starts[j + 1]]))))

rows = []
started = time.time()
for i, forced in cases:
    image = test_images[i]
    mats = get_texture_matrices(image, configs)
    x = gen.vectorizer.transform_batch([mats]).to(torch.float).to(device)
    c = int(predicted[i])
    gen.wrapped_mlp.isolate_feature = 'rank1' if forced is None else forced
    attr = gen._attribute_batch(x, [c], gen.default_n_steps)         # sets the isolation context too
    gen.wrapped_mlp.isolate_feature = 'rank1'
    k = gen.wrapped_mlp.isolation_index
    assert forced is None or k == forced
    own = int(np.searchsorted(starts, k, side='right') - 1)
    per_cfg = gen.vectorizer.inverse_transform(attr)
    prepared = prepare_radiomics_rs_image(image)
    projected = []
    rec = {'image': i, 'forced': forced is not None, 'target': c, 'k': k, 'feature': f'{table[k][0]} {table[k][1]}', 'own_config': own,
           'own_method': configs[own][0]}
    for j, ((method, params), a) in enumerate(zip(configs, per_cfg)):
        cells = a[0].detach().cpu().numpy()
        rec[f'cfg{j}_maxabs'] = float(np.abs(cells).max())
        rec[f'cfg{j}_nonzero_cells'] = int((cells != 0).sum())
        att = get_mapping_method(method, **params)(image=prepared, attributions=prepare_radiomics_rs_attributions(cells))
        rec[f'cfg{j}_map_maxabs'] = float(np.abs(att).max())
        projected.append(att / (np.max(np.abs(att)) + sys.float_info.epsilon))
    others = [j for j in range(len(configs)) if j != own]
    band = [j for j in others if configs[j][0] == configs[own][0]]
    rec['others_maxabs'] = max(rec[f'cfg{j}_maxabs'] for j in others)
    rec['others_map_maxabs'] = max(rec[f'cfg{j}_map_maxabs'] for j in others)
    rec['band_maxabs'] = max((rec[f'cfg{j}_maxabs'] for j in band), default=0.0)
    rec['own_maxabs'] = rec[f'cfg{own}_maxabs']
    rec['own_nonzero_cells'] = rec[f'cfg{own}_nonzero_cells']
    rec['attr_sum'] = float(attr.sum())
    rec['map_vs_saved_maxdiff'] = (float('nan') if forced is not None
                                   else float(np.abs(np.sum(projected, axis=0) - saved[i]).max()))
    rows.append(rec)
    if PER_CONFIG or i % 10 == 0:
        print(f'{i} k={k} {rec["feature"]} cfg{own}: own max|a| {rec["own_maxabs"]:.3g}, '
              f'others {rec["others_maxabs"]:.3g}, band {rec["band_maxabs"]:.3g}, '
              f'map vs saved {rec["map_vs_saved_maxdiff"]:.2g} ({time.time() - started:.0f}s)', flush=True)

df = pd.DataFrame(rows)
df.to_csv(f'{ROOT}/sanity_isolation{"_per_config" if PER_CONFIG else ""}.csv', index=False)
n = len(df)
print(f'\nimages {n}')
print(f'other 13 matrices exactly 0 (cells): {(df.others_maxabs == 0).sum()}/{n}; max over images {df.others_maxabs.max():.3g}')
print(f'other 13 projected maps exactly 0:   {(df.others_map_maxabs == 0).sum()}/{n}')
print(f'same-method band (e.g. other GLCM matrices) exactly 0: {(df.band_maxabs == 0).sum()}/{n}')
print(f"own matrix non-zero: {(df.own_maxabs > 0).sum()}/{n}; median non-zero cells {df.own_nonzero_cells.median():.0f}")
print(f'projection reproduces saved map: max |diff| {df.map_vs_saved_maxdiff.max():.3g}')
print(df.groupby(['own_method', 'feature']).size().sort_values(ascending=False).head(10).to_string())
