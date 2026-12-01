# SRFAMap: Statistical Radiomic Features Attribution Mapping

Code for the PhD thesis *SRFAMap: Statistical Radiomic Features Attribution Mapping for Explaining
Medical Image Classifiers* (Oleksandr Davydko, Technological University Dublin, 2026). It covers every
experiment of Chapter 3.

A classifier is trained on statistical radiomic (texture) features computed from the whole image
(GLCM, GLRLM, GLSZM, GLDM and NGTDM). SRFAMap explains a prediction as a pixel map. It uses
Integrated Gradients to attribute the predicted-class logit to the cells of the texture matrices, then
projects each cell back onto the pixels that produced it. The maps are compared with radiomic feature
activation maps (RFAM; sliding-window and Vuong et al. 2020 patch maps) and with occlusion. The
comparisons use keep-and-retrain (KAR), remove-and-retrain (ROAR) and the XAI metrics Faithfulness
Estimate, Sparseness and Relative Input Stability.

How to cite: [CITATION.cff](CITATION.cff). License: [MIT](LICENSE).

## Repository layout

| Path | Contents |
|---|---|
| `statistical_radiomics_saliency_maps.py` | Command-line entry point. One call runs a range of splits: features, training, maps, KAR/ROAR and metrics, or a single `--step`. |
| `radiomics_saliency/` | The library: feature extraction, models and training, SRFAMap/RFAM/occlusion engines, KAR/ROAR selection, XAI metrics. |
| `radiomics_rs/` | Rust extension (PyO3): texture matrices, their back-projection and incremental occluded matrices. |
| `nn/pytorch/radiomics/` | Differentiable texture-feature layers used by the classifier. |
| `data/` | Dataset loaders, held-out test drawing and the planted-shortcut datasets. |
| `experiments/` | Everything that runs or reports the thesis experiments, one folder per experiment (below). |
| `tests/` | pytest suite (962 tests). |

## Installation

You need Python 3.11 or 3.12, a Rust toolchain (`rustup`, stable) and, for real runs, an NVIDIA GPU
with CUDA. On Linux or macOS:

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
cd radiomics_rs && maturin develop --release && cd ..
pytest -q
```

On Windows, activate the environment with `.venv\Scripts\activate` instead; the other commands are
the same. Pick the PyTorch wheel index that matches your CUDA version.

`requirements.txt` pins the versions the test suite passes with: Python 3.12, x86-64, torch 2.9.1.

### Environment of the thesis runs

The thesis runs used a Linux ppc64le server with 4 × Tesla V100 16 GB. Its environment was:

- Python 3.11.8, torch 2.1.2 (CUDA 12.2), numpy 1.26.4, scipy 1.14.0
- scikit-learn 1.7.2, scikit-image 0.21.0, SimpleITK 2.4.0, pandas 2.1.1
- captum 0.7.0, quantus 0.6.0, medmnist 3.0.2

## Data

Datasets are not redistributed. Put them under one root and point `SRFAMAP_DATA` at it (default
`<repository>/datasets`); every run passes that root as `-dt`. The `-dn` names below are what the
command line and the configs use.

| `-dn` | Files under the data root | Source |
|---|---|---|
| `liver_fatty`, `liver_fatty_masked` | `liver.mat` | B-mode liver ultrasound of 55 patients (10 images each, steatosis label from biopsy): M. Byra et al., "Transfer learning with deep convolutional neural network for liver steatosis assessment in ultrasound images", *IJCARS* 13(12):1895–1903, 2018, doi:10.1007/s11548-018-1843-2. Its `.mat` file is used as `liver.mat`. The masked variant multiplies every frame by a fixed 256×256 binary liver ROI. It reads `mask.png` from the data root if present, otherwise the copy shipped in [`data/liver_mask.png`](data/liver_mask.png). |
| `raw_tuberculosis`, `tuberculosis` | `images.npy`, `images_only_roi.npy`, `labels.npy` | Shenzhen and Montgomery County chest X-ray sets: S. Jaeger et al., "Two public chest X-ray datasets for computer-aided screening of pulmonary diseases", *Quant. Imaging Med. Surg.* 4(6):475–477, 2014. 800 images resized to 256×256 (uint8), 406 normal / 394 TB. `images_only_roi.npy` keeps only the lung fields. |
| `kermany_pneumonia` | `kermany_pneumonia_64.npz` | Pediatric chest X-rays: D. S. Kermany et al., *Cell* 172(5):1122–1131, 2018; data on Mendeley Data, doi:10.17632/rscbjbr9sj.3. Build the file with `experiments/common/build_kermany_pneumonia.py` (see below). |
| `medmnist_blood` | none (downloaded by `medmnist`) | BloodMNIST, 64×64: J. Yang et al., "MedMNIST v2", *Scientific Data* 10:41, 2023 (from Acevedo et al., *Data in Brief* 30, 2020). Train, validation and test are pooled and re-split (`--pool-splits`). |

The Kermany file has one image per patient, balanced by class, with MedMNIST preprocessing. This
makes every split patient-disjoint:

```bash
python -m experiments.common.build_kermany_pneumonia \
    --source <...>/ZhangLabData/CellData/chest_xray --out $SRFAMAP_DATA/kermany_pneumonia_64.npz
```

Every split draws its own held-out test set (`--resample-heldout`). For liver it is grouped by
patient. A split's train/dev pool is divided into five patient-grouped folds, and the fold model
with the lowest dev loss is kept (`--train-folds 5`, the default).

## Running the experiments

Run everything from the repository root, scripts as modules (`python -m experiments.<folder>.<script>`).
Results go to `SRFAMAP_RESULTS` (default `<repository>/results`). One result tree per dataset
variant, one folder per split:

```
$SRFAMAP_RESULTS/<tree>/<split>/              base model, maps/, completeness.json, faithfulness_*.csv
$SRFAMAP_RESULTS/<tree>/<split>/<condition>/  one KAR/ROAR retrain, e.g. keep_postop_p10, retrained_rfam1_vuong_p7_postop_p100
```

Condition names:
- `keep_` is KAR and `retrained_` is ROAR.
- `postop`, `random-control` and `least-attributed` are the top, random and bottom selections.
- `rfam<r>_<variant>` is RFAM rank r; no rank means SRFAMap, and `occ_` means occlusion.
- `p<share>` is the share of the image kept or removed.

### The thesis grid: `experiments/common/pipeline.py`

[`experiments/common/pipeline_thesis.json`](experiments/common/pipeline_thesis.json) defines every
job of experiments 1, 2, 4, 6 and 7: 20 entries, 20 splits each. `pipeline.py` turns each entry into
jobs:
- the base pass: features, training, SRFAMap maps;
- RFAM and occlusion map caches;
- one job per KAR/ROAR condition;
- the metrics.

It runs these jobs on the GPUs within a per-GPU memory budget. All state is on disk, so a stopped
run resumes where it left off.

```bash
python -m experiments.common.pipeline --config experiments/common/pipeline_thesis.json --dry-run   # the plan
python -m experiments.common.pipeline --config experiments/common/pipeline_thesis.json             # run (Linux)
python -m experiments.common.pipeline --config experiments/common/pipeline_thesis.json --export-jobs jobs.json
```

`--export-jobs` writes every job's command line, dependencies and output files as JSON, for another
scheduler. Adjust `gpus`, `budget_mib` and the job caps in the config to your machine. The full grid
is 22,320 jobs (20,740 of them retrains), many GPU-days.

Before the single-feature and random-weight entries can run, copy the trained models of the base
trees into their trees. These entries are `"seeded"`: they never train, and a split without a copied
model gets no jobs.

```bash
for t in liver_logit liver_masked_logit raw_tuberculosis_logit tuberculosis_masked_logit \
         kermany_pneumonia_gl64 bloodmnist_pool_gl64; do
  for d in isolate_feature random_weights; do
    python -m experiments.common.seed_model_tree --src $SRFAMAP_RESULTS/$t \
        --dst $SRFAMAP_RESULTS/$d/$t --splits 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19
  done
done
```

The large RFAM grids read their maps from a per-tree store. Build it once per tree, after the base
pass: `python -m experiments.common.build_rfam_store --config experiments/common/pipeline_thesis.json --entry <name>`.

Tables, read-only from the result trees:

```bash
python -m experiments.common.results_all          # KAR/ROAR test MCC per tree, map, share, strategy -> results_all.csv
python -m experiments.common.xai_table            # XAI metrics per tree and map, pooled per-image medians
cd $SRFAMAP_RESULTS && python -m experiments.common.export_results_cv5 > results_cv5.csv   # one long CSV
python -m experiments.common.render_results_md results_cv5.csv                             # Markdown report
```

### Experiment 1: full-field keep-and-retrain; Experiment 2: ROI segmentation

These are the base trees of `pipeline_thesis.json`. Full field: `liver_logit`,
`raw_tuberculosis_logit`, `kermany_pneumonia_gl64` and `bloodmnist_pool_gl64`. ROI only:
`liver_masked_logit` and `tuberculosis_masked_logit`.

| Map | KAR/ROAR shares |
|---|---|
| SRFAMap | 10, 30, 50, 70, 90 and 100% |
| Sliding RFAM, ranks 1–3 | 10–90% |
| Vuong RFAM, ranks 1–3 | 100% only (binary maps) |
| Occlusion, 7×7 | KAR 10–90% |
| Least-valuable-feature RFAM control | KAR only |

Every map also gets the XAI metrics.

Further analyses on the same trees, in `experiments/exp1_exp2_keep_and_retrain/` and
`experiments/common/`:
- **TB results per origin site:** `tb_site_map` recovers each image's site (Shenzhen or Montgomery), then `tb_site_performance` reports the base models per site.
- **Agreement of SRFAMap with occlusion:** `occlusion_agreement` compares patch sums, `diagnostics/occlusion_pixel_correlation` compares pixels.

### Experiment 3: planted shortcut

`experiments/exp3_planted_shortcut/`. A label glyph is planted in the liver images; the datasets
are in `data/datasets.py` (`SHORTCUT_DATASETS`). The test checks whether SRFAMap finds the glyph.

```bash
python -m experiments.exp3_planted_shortcut.run_shortcut_local cv5 0 liver_masked_shortcut16fatty1out
```

`run_shortcut_local` runs on one GPU, for one split:
1. Base pass.
2. Gate: the model must learn the shortcut (test MCC 1).
3. SRFAMap KAR and ROAR at 10%.
4. The glyph attribution report.
5. The counterfactual report.

The modes `plain`, `stratified` and `noise` rebuild the maps of the plain model under other IG
references. `shortcut_glyph_roar` removes only the glyph, `shortcut_glyph_flip` and
`shortcut_glyph_pos_flip` relate glyph attribution to prediction flips, and
`shortcut_reference_summary` tabulates splits and references.

### Experiment 4: model randomisation

The `*_rand_cv5` entries of `pipeline_thesis.json` (trees under `random_weights/`) rebuild the SRFAMap
maps with the weights re-initialised (`--randomize-weights split`, one seed per split) and run
SRFAMap KAR 10% on them. `random_weights_kar` reports them against the trained maps and the random
baseline:

```bash
python -m experiments.exp4_model_randomisation.random_weights_kar
```

To measure how similar the trained and random-weight maps are, first rebuild the test maps of each
split with re-initialised weights. Then score them per image:

```bash
python statistical_radiomics_saliency_maps.py --step randomization --randomization-seed <k> \
    --randomization-dir <random-root> ...
python -m experiments.exp4_model_randomisation.model_randomization_compare \
    --trained-root $SRFAMAP_RESULTS --random-root <random-root> --out <dir> --seed '*'
```

The first command takes the CLI arguments of the tree's map jobs (`--export-jobs` lists them). Give
each split its own `--randomization-seed`: one seed shared by all splits would make every split the
same random network. `--seed '*'` pairs every split with the seed it was run with.

### Experiment 5: IG reference draws

The reported maps use one stratified training image per class as the IG reference (seed 0).
`experiments/exp5_reference_draws/refdraw_cli` redraws the reference with another seed. The queue
below:
1. copies each `liver_masked_logit` model;
2. rebuilds its maps under seeds 1–3;
3. runs SRFAMap KAR 10%.

```bash
python -m experiments.common.make_queues --refdraw-seeds 1,2,3 --refdraw-splits 0-19 --out refdraw.txt
bash experiments/common/runner.sh refdraw.txt 0,1,2,3 2      # queue file, GPUs, chains per GPU
python -m experiments.common.collect refdraw > refdraw_kar_p10.json
```

`experiments/diagnostics/ig_reference_study` and `ig_steps_study` (driven by
`run_ig_reference_study`) compare test maps across references and IG step counts without retraining.

### Experiment 6: grey levels

- **Liver ROI at 64 levels:** the `liver_masked_gl64_cv5` entry; report with `python -m experiments.exp6_grey_levels.liver_grey_levels_report`.
- **Kermany at 256 levels:** the `kermany_pneumonia_logit_cv5` entry provides the base models, the SRFAMap maps and SRFAMap KAR 10%. The RFAM maps and the 100% KAR conditions come from a queue:

```bash
python -m experiments.common.make_queues --kermany-splits 0-19 --out kermany256.txt
bash experiments/common/runner.sh kermany256.txt 0,1,2,3 2
python -m experiments.common.collect kermany > kermany256_kar.json
```

The Kermany results compare against `kermany_pneumonia_gl64`.

### Experiment 7: single feature

The `*_iso_cv5` entries (trees under `isolate_feature/`) rebuild the SRFAMap maps through each image's
own RFAM rank-1 feature only (`--isolate-feature rank1`). They then run SRFAMap KAR 10% and 100% and
the SRFAMap metrics.

```bash
python -m experiments.exp7_single_feature.isolate_feature_summary   # vs whole-model SRFAMap
python -m experiments.exp7_single_feature.isolate_feature_vs_rfam   # vs sliding RFAM rank 1
```

`isolate_feature_sanity` checks on real maps that every other texture matrix gets exactly zero
attribution. `run_isolate_feature_local`, `single_feature_pick` and `isolate_feature_report` are the
one-split pilot.

### Diagnostics

`experiments/diagnostics/` holds the checks behind statements in the thesis. None of them retrains the
reported models.

- **IG completeness:** `completeness_steps`.
- **IG references and step counts:** `ig_reference_study`, `ig_steps_study`.
- **Expected-Gradients averaging:** `eg_occlusion_pilot`.
- **GLSZM zone-size clipping on BloodMNIST:** `glszm_unclipped`, `glszm_full`, `glszm_diag`, plus the `*_run.sh` drivers.
- **Nucleus attribution on BloodMNIST:** `nucleus_attribution_trace`.
- **ROAR removal-set fragmentation:** `fragmentation_stats`.
- **Pixel-level occlusion agreement:** `occlusion_pixel_correlation`.
- **SRFAMap scaling fix:** `absmax_prepost`.
- **Cross-validated training length:** `inner_cv_pilot`.

## Tests

```bash
pytest -q
```

Some tests compare the Rust and torch texture features with PyRadiomics; they need the pinned
PyRadiomics commit from `requirements.txt`. They read the few sample images in `tests/data/`, so no
dataset is needed.
