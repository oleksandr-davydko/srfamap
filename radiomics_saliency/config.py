"""Shared mutable runtime state for the experiment pipeline.

``device``, ``image_max_width``, ``mlp_hidden_size`` and ``mlp_hidden_layers`` are set
once by the CLI entrypoint and read from other modules at call time, so import this module
(``from radiomics_saliency import config``) rather than importing the attributes
directly.
"""

device = None
image_max_width = 64

# Width of every hidden layer of StatisticalRadiomicMLP. Lowering it constrains model
# capacity, which is the point of a capacity check: base weights are architecture
# specific, so a run at a different width needs its own result tree and its own
# saliency maps rather than reusing a 128-wide run's cache.
mlp_hidden_size = 128

# Number of hidden layers of StatisticalRadiomicMLP. 4 is the architecture every existing
# result tree was trained under; raising it deepens the net without changing its width.
# Like the width, this is baked into the cached weights, so a run at a different depth
# needs its own result tree and its own saliency maps.
mlp_hidden_layers = 4

# Dropout probability after every hidden block but the last. 0.2 is what every existing
# result tree was trained with. It does not change the weight shapes, but a model trained
# at another rate is a different model, so it belongs in its own result tree too.
mlp_dropout = 0.2

# Mini-batch size for base training AND for every ROAR/KAR retrain, so a run is internally
# consistent. 60 is what the result trees up to 18_08_2026 were trained at; it is NOT a
# free parameter to tune per condition, because the retrain protocol has to match the base.
#
# Depth interacts with it, and the interaction survives the double-softmax fix. Measured on
# liver split 0 under the corrected raw-logit loss: a 64-wide 8-layer MLP still collapses
# to MCC 0 in 4 of 6 runs at batch 60, because ~467 training images give only ~7 updates
# per epoch and the patience-40 window closes before it escapes. At batch 16 (~29 updates
# per epoch) the same architecture reaches dev MCC 0.972-1.000 in 6 of 6 runs. Depth 4 is
# stable at either. So a deep run needs this lowered, and both arms of a depth comparison
# must then share one value or depth and batch size are confounded.
train_batch_size = 60

# Folds of the train/dev pool that every training runs on (training.train_on_folds): one
# model per fold by lowest dev loss, with patience and no warm-up or snapshot, and the model
# of the fold with the lowest dev loss is kept. warmup_epochs, snapshot_epoch and
# selection_criterion then have no effect. 0 is the single train/dev split those settings
# drive, which every tree before 2026-11-07 was trained under: a retrain in such a tree needs
# 0 too (training.check_training_rule). Base model and retrains always share one value.
train_folds = 5

# Quadrature of SRFAMap's Integrated Gradients (SaliencyMapGenerator's margin target: the
# saliency maps, the completeness check and the metrics' SMM); the step count is
# --saliency-n-steps (default 32). 'gausslegendre' is captum's rule. 'packed' maps
# Gauss-Legendre nodes in u on [0, 1] to a = u^p / (u^p + (1 - u)^p), p = ig_packed_power,
# packing nodes near both path ends, where the NGTDM presence gate
# (nn/pytorch/radiomics/ngtdm.py, PRESENCE_TAU) and GLCM's p*log(p) terms change steeply.
# Measured with the gate on split 0 (16 test images; median relative completeness error,
# kermany / liver): gausslegendre 32: 2.1% / 1.0%, 64: 1.0% / 0.6%; packed 32: 3.3% / 1.2%,
# 64: 3.5% / 1.2%, 128: 1.0% / 0.4%. Without the gate (every map before 2026-10-04,
# gausslegendre 32) kermany was 16.9% and did not improve with steps. So the gate does the
# work; gausslegendre at 32 steps is kept (user decision, 2026-10-04: 64 would halve the
# remaining error at twice the cost). packed stays available. RFAM's own IG (the global-feature ranking, activation_ig_steps) uses neither setting.
ig_rule = 'gausslegendre'
ig_packed_power = 3

# Voxel-based extraction settings for the radiomic feature activation maps (RFAM).
#
# These are NOT free parameters -- PyRadiomics' defaults make the maps degenerate on
# 8-bit greyscale medical images. At the default binWidth of 25 a 0-255 image discretises
# to ~10 grey levels globally and typically ONE level inside a local kernel, so every
# texture feature evaluates to the same value everywhere: measured on liver split 0, 39 of
# 83 test maps were entirely empty and the live ones carried a median of 4 distinct values
# (half of them 2 or fewer, several exactly 1). A map with one distinct value ranks no
# pixel above another, so a ROAR/KAR selection over it measures tie-breaking order rather
# than attribution.
#
# binWidth 5 gives ~51 levels and restores a graded map (29,430 distinct values of 30,118
# pixels on the same image), and revives the seven features -- glcm MCC, ClusterShade,
# ClusterProminence, DifferenceVariance and ngtdm Strength, Busyness, Complexity -- that
# produce no voxel map at all at the coarser binning.
#
# binWidth 1 (the current value) is the classifier's own discretisation: with the
# radiomics_rs backend's zero-anchored bins a level is intensity + 1, exactly what the
# texture layers -- and so SRFAMap -- see, which is also Vuong et al.'s requirement that
# local and global features share one discretisation. Its cost, measured on the sample
# images with the 7x7 kernel: a kernel then holds up to ~45 distinct levels in 49 pixels,
# so GLCM MCC crowds towards 1 (kermany MCC at distance 3: median 1.0, 470 distinct
# values) and the GLDM/GLSZM entropies near their log2(49) ceiling; Contrast,
# Correlation, Imc1, Busyness and Complexity stay fully graded. The 'pyradiomics' backend
# anchors bins at the ROI minimum, so its binWidth-1 levels are shifted, and at ~230 levels
# its dense GLCMs take ~20 s per 64px map and gigabytes of memory per 256px map.
activation_bin_width = 1
# kernelRadius 1 returns a map narrower than the image (256x254 observed), which then goes
# through the bounding-box padding branch and lands misaligned with the source pixels. 3
# returns a full-size map.
activation_kernel_radius = 3
# Which implementation builds the sliding-window RFAM maps. 'radiomics_rs' (default;
# engines/voxel_features.py) builds the per-voxel kernel matrices in Rust and evaluates
# the feature in batched torch, ~100x faster than 'pyradiomics', the extractor every
# result tree up to 2026-10-03 used. The two are not interchangeable: 'radiomics_rs' maps
# GLCM and GLRLM features in the classifier's own single direction (the config's
# angle/distance; horizontal runs), where PyRadiomics averaged over every direction, it
# bins grey levels from 0 (binWidth 1 = the classifier's levels) where PyRadiomics bins
# from the ROI minimum, and it does not reproduce PyRadiomics zeroing whole MCC maps on an
# empty GLCM angle. At binWidth 1 'pyradiomics' is impractical anyway (dense ~230-level
# GLCMs: ~20 s per 64px map, gigabytes per 256px map). Cache names keep the two apart
# (rfam_engine.rank_file_path).
activation_backend = 'radiomics_rs'
# Where the 'radiomics_rs' backend runs GLCM MCC's eigen-solves: 'cpu' (LAPACK) or None
# for the feature device. CPU is the default because the batched float64 GPU solver is
# ~20x slower on these small matrices and fails to converge on some kernels PyRadiomics
# handles. RFAM maps are forward-only; the classifier's differentiable MCC
# (GlcmFeatures, used by SRFAMap) does not go through this.
activation_mcc_eigen_device = 'cpu'
# Integrated-Gradients steps of the global-feature ranking that picks each image's RFAM
# features (ranks 1-3, neg, zero): IG of the bare MLP over the standardised global features.
# 5 until 2026-11-08; raised to 20 (user decision) so the ranking cannot be questioned for a
# coarse path integral. RFAM caches record it (rfam_engine) and one built with another
# value is refused; caches without the record are the old 5-step ones.
activation_ig_steps = 20
# Take sliding-window RFAMs from the tree's shared store of (image, feature) maps and cache
# each split's ranks as references into it (engines/rfam_store.py, --rfam-store). Off: every
# split builds and stores its own maps, as every tree before 2026-11-08.
rfam_store = False
# Binarise every RFAM as Vuong et al. define their activation maps (Front. Oncol. 2020):
# a pixel is activated (1) when its local feature value exceeds the training cohort's
# median of the global feature, else 0. Off by default: the maps then carry the graded
# local feature value, which ROAR/KAR rank on. Caveat when on: the classifier's global
# features use 256 raw grey levels over the whole image, the maps activation_bin_width
# levels in a kernel, so for most features every pixel falls on the same side of the
# median (measured on a liver frame: 9 of 11 features had 0-1.6% or 100% of the ROI
# activated) -- Vuong et al. require one discretisation for local and global features.
# Thresholded maps are cached under their own name (rfam_engine.rank_file_path).
activation_median_threshold = False

# How RFAM local features are taken. 'sliding' (default): a value for every ROI pixel from
# the kernel around it (activation_kernel_radius), the backend set by activation_backend.
# 'vuong': Vuong et al.'s method (Front. Oncol. 2020, doi:10.3389/fonc.2020.578895;
# engines/vuong_rfam.py) as a baseline to compare against -- non-overlapping patches of
# vuong_patch_size placed to cover the ROI with the fewest patches, patches with fewer
# than vuong_min_roi_fraction ROI pixels dropped, each patch's feature computed by the
# classifier's own matrix code and texture layer (so local and global features share
# discretisation and definition), and the map always binarised at the training median
# (activation_median_threshold and activation_backend/bin width/kernel do not apply).
activation_method = 'sliding'
# Vuong et al. used 3x3x3 at texture distance 1 and advise larger patches for larger
# distances; the configs here reach GLCM distance 3 and GLDM delta 5.
vuong_patch_size = 7
# A third of the patch: Vuong et al. dropped patches with fewer than 9 of 27 ROI voxels.
vuong_min_roi_fraction = 1 / 3

# Standard deviation, in 8-bit grey levels, of the Gaussian input perturbation used by the
# Relative Input Stability metric. quantus' default -- uniform noise in [0.02, 0.2] --
# never survives the pipeline: both explanation paths and the model's feature extraction
# work on uint8 images, so +0.2 truncates back to the original pixel and the perturbed
# explanation is identical to the original (RIS exactly 0 for most images). The noise is
# rounded to whole grey levels, so it is always visible after discretisation.
#
# sigma 10 is chosen so the perturbation reaches BOTH explanation paths. The classifier
# (and so SMM) reads all 256 grey levels and sees almost any change, but RFAM bins at
# activation_bin_width=5, which absorbs sub-bin noise: measured on 200 kermany images, the
# share of tissue pixels that change RFAM bin is 31% at sigma 2, 63% at 5 and 80% at 10.
# A small sigma would therefore make RFAM look stable through quantisation rather than
# through the explanation itself. The price is realism: the images' own acquisition noise
# is ~1.5 grey levels (wavelet MAD; p90 2.3), so sigma 10 is several times larger, and
# more perturbations flip the prediction, which RIS records as NaN.
# The sigma is in grey levels of a 256-level image: with --grey-levels L it is scaled to
# sigma * L / 256 and the noisy pixels are clipped to [1, L] (ris_noise_settings), so a
# 64-level tree gets the same relative noise as a 256-level one (2026-11-08: unscaled, it
# flipped 50% of Kermany gl64 predictions against 13% scaled and 17% on Kermany 256).
ris_noise_sigma = 10.0

# Which dev statistic picks the checkpoint during training: 'mcc' keeps the epoch with the
# highest dev MCC (the original behaviour), 'loss' the epoch with the lowest dev
# cross-entropy. Dev MCC moves only when a prediction flips, so on a small dev set (liver:
# ~7 patients) it takes a handful of values, ties across many epochs and rewards a lucky
# epoch; dev loss is continuous in the predicted probabilities. Patience is counted on the
# chosen statistic either way.
selection_criterion = 'mcc'

# Class weighting of the training loss: 'none' (the original, unweighted cross-entropy)
# or 'balanced' (weights inversely proportional to each class's share of the training
# indices). With 'balanced' the dev loss used by selection_criterion='loss' is weighted
# the same way.
class_weighting = 'none'

# Epochs trained before checkpoint selection and patience start (0 = original behaviour).
# On liver the original loop picked its checkpoint by epoch ~15 (median; ~40% by epoch 10)
# from a ~7-patient dev set, i.e. mostly a lucky dev score on a barely trained model.
warmup_epochs = 0

# Epoch inside the warm-up whose model is kept as a candidate checkpoint regardless of its
# dev score; later epochs must beat it (0 = none). See ModelTrainer.train_model.
snapshot_epoch = 0

# Adam learning rate of every training (base model and KAR/ROAR retrains). 1e-4 was the
# hard-coded value until 2026-10-20; --learning-rate tests smaller ones (liver KAR runs whose
# dev predictions lock in within ~20 epochs).
learning_rate = 1e-4

# Grey levels the tissue intensities are quantised to before any texture computation
# (radiomics_saliency/preprocessing.py; review weakness 5, 2026-10-27). 256 = the raw 8-bit
# levels every existing result tree used. Features, weights and maps of another value are
# a different run: the value is stamped into feature_version.json and checked on reuse.
grey_levels = 256

# Zone-size columns of the classifier's GLSZM; larger zones are clipped into the last one.
# 0 = the image width, the value every existing result tree used (GLRLM keeps the image
# width either way: a horizontal run cannot be longer). On BloodMNIST 64x64 the width clips
# zones in 90% of images (~9% of pixels); the largest zone over all 17,092 images is 1,830
# px (2026-10-31), so --glszm-max-size 1830 clips none. Stamped and checked like grey_levels.
glszm_max_size = 0

# Global feature index (into global_feature_table) SRFAMap attributes through alone, 'rank1'
# for each explained image's own RFAM rank-1 feature (rank_activation_features), or None.
# With an index the explanation wrapper holds the other features at the image's own values,
# so IG reaches only that feature's texture matrix and the map shows how the feature's cells
# move the target (completeness: f(x) - f(x with that feature at the reference's value)).
# The model is not changed. Stamped into the saliency meta and checked on reuse (2026-11-11).
isolate_feature = None

# Random-weight SRFAMap maps (model randomisation, Adebayo et al. 2018) for KAR (2026-11-19):
# None, 'split' (a seed of its own per split, from steps.randomization.weight_seed) or an int
# seed. The trained model of the split predicts the labels, then its weights are re-initialised
# in memory and the train/dev/test maps are built with the random model; weights.pth is never
# written and nothing is trained. random_weights_seed is the seed resolved for the current
# split by the pipeline driver; it is stamped into the saliency meta and checked on reuse, so
# a random-weight map never passes for a trained-model map, nor the reverse.
randomize_weights = None
random_weights_seed = None
