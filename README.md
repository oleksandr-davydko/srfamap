# Statistical Radiomics Saliency Maps

Standalone publication-ready export of the saliency-map experiment from the original `image_processing` workspace.

## Included Code

- `statistical_radiomics_saliency_maps.py` as the experiment entrypoint (CLI argument parsing)
- `radiomics_saliency/` contains the experiment pipeline (feature extraction, models, training, saliency-map generation, visualization)
- `data/` contains dataset loaders
- `nn/pytorch/radiomics/` for statistical radiomics feature layers and classifiers
- `radiomics_rs/` for the Rust-backed texture-matrix and saliency-map extension

## Setup

1. Create and activate a Python environment.
2. Install a Rust toolchain because `radiomics_rs` is built locally.
3. Install maturin
4. Build radiomics_rs and install into env: maturin develop --release
3. Install Python dependencies:

```bash
pip install -r requirements.txt
```

## Example Run

```bash
python statistical_radiomics_saliency_maps.py \
  -b 0 \
  -e 1 \
  -d 0 \
  -dt /path/to/datasets \
  -dn medmnist_derma \
  -r ./results/run_ \
  -m mlp \
  -st True
```

## Parameters

The script exposes the following command-line arguments:

- `-b`, `--begin`: First experiment iteration index, inclusive. The script loops over `range(begin, end)`.
- `-e`, `--end`: Final experiment iteration bound, exclusive.
- `-d`, `--device`: CUDA device index used as `cuda:{device}`. Example: `0` for `cuda:0`.
- `-dt`, `--datapath`: Path to the dataset root directory. The expected files depend on `--datasetname`.
- `-dn`, `--datasetname`: Dataset selector. Supported values in the exported loader are `tuberculosis`, `raw_tuberculosis`, `liver_fatty`, `liver_fatty_masked`, `medmnist_pneumonia`, `medmnist_derma`, `brain_mri`, and `mnist`.
- `-f`, `--features`: Experiment name suffix used in the output path as `resultdir + features + /iteration`. In the current script this does not change the extracted feature set.
- `-a`, `--alpha`: Integer alpha parameter forwarded to the experiment configuration. Default: `0`.
- `-dl`, `--delta`: Integer delta parameter forwarded to the experiment configuration. Default: `1`.
- `-z`, `--omitzeros`: Boolean flag controlling zero handling in radiomics computations. Default: `True`.
- `-r`, `--resultdir`: Output directory prefix. Each run is saved under `resultdir/features/iteration`.
- `-st`, `--skiptraining`: If `True`, reuse an existing `weights.pth` from the run directory instead of training a new model. Default: `False`.
- `-m`, `--model`: Classifier type. Supported values are `mlp` and `transformer`.
- `--saliency-batch-size`: Batch size used during saliency-map generation. Default: `4`.
- `--saliency-n-steps`: Number of Integrated Gradients steps used for saliency generation. Default: `5`.
- `--profile-saliency`: Enable timing/profiling output for saliency and activation map generation. When enabled, profiling data is written to `saliency_profile.json`.
- `--skip-saliency-generation`: Skip generating train/dev/test saliency maps and reuse the cached `.npy` maps from a previous run. Required if the ROAR or metrics steps are enabled but saliency generation is skipped.
- `--skip-roar`: Skip the ROAR (remove top-saliency pixels and retrain) step.
- `--skip-metrics`: Skip activation map generation, visualization, and faithfulness metric computation.
- `--activation-method {sliding,vuong}`: How radiomic feature activation maps (RFAM) are built. `sliding` (default): every ROI pixel gets the feature value of the kernel around it (the enhanced RFAM). `vuong`: Vuong et al. 2020 (doi:10.3389/fonc.2020.578895) -- non-overlapping patches, patches with few ROI pixels dropped, the classifier's own feature definitions, binarised at the training median of the global feature. Maps, ROAR/KAR directories (`retrained_rfam<rank>_<variant>_...`) and metrics files (`faithfulness_<variant>.csv`) carry the variant, so both can run against one model.
- `--activation-backend {radiomics_rs,pyradiomics}`: Sliding-window implementation. `radiomics_rs` (default) builds kernel matrices in Rust and features in batched torch; `pyradiomics` reproduces result trees made before 2026-10-03 (use with `--activation-bin-width 5`).
- `--activation-bin-width`: Grey-level bin width of sliding-window RFAMs. Default `1` = the classifier's grey levels.
- `--activation-kernel-radius`: Sliding-window kernel radius. Default `3` (7x7).
- `--activation-median-threshold`: Binarise sliding-window RFAMs at the training median, as Vuong et al. do (Vuong maps are always binary).
- `--vuong-patch-size`, `--vuong-min-roi-fraction`: Vuong patch side (default `7`; the paper used 3) and the minimum share of ROI pixels a kept patch needs (default `1/3`, the paper's 9 of 27).
- `--eg-baseline-chunk`: Number of Expected-Gradients baselines whose Integrated Gradients are computed in a single batched call during saliency generation. Higher values are faster but use more GPU memory; `1` disables batching (one call per baseline). Automatically falls back to `1` on an out-of-memory error. Default: `4`.

## Dataset-Specific Inputs

- `tuberculosis`: expects `images_only_roi.npy` and `labels.npy` under `--datapath`.
- `raw_tuberculosis`: expects `images.npy` and `labels.npy` under `--datapath`.
- `liver_fatty`: expects `liver.mat` under `--datapath`.
- `liver_fatty_masked`: expects `liver.mat` and `mask.png` under `--datapath`.
- `brain_mri`: expects `brain_mri_train.npy`, `brain_mri_test.npy`, `brain_mri_train_labels.npy`, and `brain_mri_test_labels.npy` under `--datapath`.
- `medmnist_pneumonia`, `medmnist_derma`, `mnist`: downloaded automatically by the dataset loader.

## Notes

- Dataset assets are not bundled in this export.
- The script expects the same dataset naming conventions as the original experiment code.
- The editable dependency in `requirements.txt` installs the bundled `radiomics_rs` package from this repository.
- See `DEPENDENCIES.md` for the dependency walk used to assemble this export.