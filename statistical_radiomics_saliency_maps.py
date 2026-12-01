import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["RUST_BACKTRACE"] = "full"
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

import argparse

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from data.datasets import (heldout_is_drawn, load_dataset_with_heldout_test,
                           official_train_size, subsample_loaded_dataset)
from radiomics_saliency import config
from radiomics_saliency.preprocessing import quantise_grey_levels
from radiomics_saliency.engines import rfam_engine
from radiomics_saliency.experiment import run_experiment
from radiomics_saliency.pipeline.driver import run_single_step


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        prog='Second-order statistical radiomic features saliency maps benchmark')
    parser.add_argument('-b', '--begin', type=int)
    parser.add_argument('-e', '--end', type=int)
    parser.add_argument('-d', '--device', type=int, help='GPU index; negative runs on the CPU')
    parser.add_argument('-dt', '--datapath', type=str)
    parser.add_argument('-dn', '--datasetname', type=str)
    parser.add_argument('-a', '--alpha', type=int, default=0)
    parser.add_argument('-dl', '--delta', type=int, default=1)
    parser.add_argument('-z', '--omitzeros', type=bool, default=True)
    parser.add_argument('-r', '--resultdir', type=str)
    parser.add_argument('-st', '--skiptraining', type=bool, default=False)
    parser.add_argument('-m', '--model', type=str)
    parser.add_argument('--subsample', type=int, default=0,
                        help='Keep only this many images in total (0 = all), drawn '
                             'stratified by label with the train/dev and test proportion '
                             'preserved. Feature extraction and IG both scale with image '
                             'count, so this is the lever for turnaround on large '
                             'datasets. Results are not comparable with full-data runs.')
    parser.add_argument('--balance-labels', action='store_true',
                        help='With --subsample, take an equal number of images per class '
                             'instead of preserving the source distribution. Changes the '
                             'task -- a class that is rare in the source is no longer rare '
                             'in the subsample -- so metrics are not comparable with '
                             'unbalanced runs.')
    parser.add_argument('--pool-splits', action='store_true',
                        help="Merge the dataset's shipped test split back into the pool "
                             'and redraw the held-out set from all images (PneumoniaMNIST, '
                             'BloodMNIST). With --subsample the pool is cut once, before the '
                             'held-out draw. Mutually exclusive with --official-splits.')
    parser.add_argument('--resample-heldout', action='store_true',
                        help='Redraw the held-out test set in every iteration (seeded by '
                             'the iteration index) instead of holding one fixed test set '
                             'out of all of them -- full Monte-Carlo cross-validation, so '
                             'the spread across iterations includes test-set sampling. '
                             'Each split index always maps to the same draw, so separate '
                             'base/ROAR/metrics invocations of one split agree. Only for '
                             'datasets whose held-out set is drawn rather than shipped.')
    parser.add_argument('--official-splits', action='store_true',
                        help="Use the dataset's own published train/val/test division "
                             'instead of resampling train/dev. For PneumoniaMNIST that is '
                             '4708/524/624 exactly as distributed, which is the protocol '
                             'published benchmarks are scored under. Only one split '
                             'exists, so run a single iteration.')
    parser.add_argument('--hidden-size', type=int, default=128,
                        help='Width of every hidden layer of the MLP (default: 128). '
                             'Lowering it constrains capacity. Cached base weights are '
                             'architecture specific, so a run at a different width needs '
                             'its own --resultdir and regenerates its own saliency maps.')
    parser.add_argument('--dropout', type=float, default=0.2,
                        help='Dropout probability after every hidden block but the last '
                             '(default: 0.2, the rate every existing result tree was '
                             'trained with). See config.mlp_dropout.')
    parser.add_argument('--hidden-layers', type=int, default=4,
                        help='Number of hidden layers of the MLP (default: 4, the depth '
                             'every existing result tree was trained at). Doubling it '
                             'deepens the network at unchanged width. Cached base weights '
                             'are architecture specific, so a run at a different depth '
                             'needs its own --resultdir and regenerates its own saliency '
                             'maps.')
    parser.add_argument('--batch-size', type=int, default=60,
                        help='Mini-batch size for base training and for every ROAR/KAR '
                             'retrain (default: 60, what the result trees up to 18_08_2026 '
                             'used). Lower it for deep models: at 60 an 8-layer MLP gets '
                             'only ~7 updates per epoch on liver and still collapses to '
                             'MCC 0 in 4 of 6 runs, while at 16 it trains reliably. Both '
                             'arms of a depth comparison must share one value, or depth '
                             'and batch size are confounded.')
    parser.add_argument('--saliency-batch-size', type=int, default=4)
    parser.add_argument('--saliency-n-steps', type=int, default=32,
                        help='Integrated-Gradients steps for SRFAMap (config.ig_rule). With the '
                             'NGTDM presence gate (2026-10-04) the median completeness error at '
                             '32 is 2.1%% on kermany, 1.0%% on liver; 64 halves it at twice the '
                             'cost.')
    parser.add_argument('--attribution-mode', type=str, default='pairwise',
                        choices=['pairwise', 'ovr_margin', 'logit'],
                        help="Multi-class IG target: pairwise (predicted vs runner-up), "
                             "ovr_margin (predicted vs rest), or logit (raw class logit).")
    parser.add_argument('--eg-samples', type=int, default=1,
                        help='Number of Expected-Gradients baselines averaged per attribution.')
    parser.add_argument('--eg-baseline-offset', type=int, default=0,
                        help='Index in the EG baseline pool of the first reference used (default 0 '
                             '= the first pool image, as every reported map). Maps made at another '
                             'offset are a different run and are stamped as such.')
    parser.add_argument('--eg-baseline-pool', type=int, default=64,
                        help='Number of training images sampled to form the EG baseline pool.')
    parser.add_argument('--eg-baseline-chunk', type=int, default=4,
                        help='Number of EG baselines whose Integrated Gradients are computed in a '
                             'single batched call. Higher = faster but more GPU memory; 1 disables '
                             'batching. Falls back to 1 automatically on out-of-memory.')
    parser.add_argument('--ig-baseline', type=str, default='eg', choices=['eg', 'zero', 'stratified'],
                        help='IG reference point: eg (Expected Gradients averaged over a pool '
                             'of real training texture matrices, default), zero (the '
                             'all-zeros texture matrix) or stratified (one training image per '
                             'class, averaged). The zero matrix is singular for normalized '
                             'radiomic features and may produce NaN attributions.')
    parser.add_argument('--completeness-sample', type=int, default=0,
                        help='Number of test images used for the completeness diagnostic (0 to skip).')
    parser.add_argument('--profile-saliency', action='store_true')
    parser.add_argument('--skip-saliency-generation', action='store_true',
                        help='Skip generating train/dev/test saliency maps; reuse cached maps '
                             'from a previous run (required if ROAR or metrics steps are enabled).')
    parser.add_argument('--skip-roar', action='store_true',
                        help='Skip the ROAR (remove-top-saliency-pixels-and-retrain) step.')
    parser.add_argument('--roar-sign', type=str, default='postop',
                        choices=['postop', 'random-control', 'least-attributed', 'both', 'class-prior'],
                        help="Which pixels the ROAR/KAR selection targets: postop (top "
                             "share of the positives, default -- the primary strategy), "
                             "random-control (size-matched random tissue draw, the "
                             "baseline postop must beat), least-attributed (the map's own "
                             "bottom-ranked tissue pixels, same count as postop), or both "
                             "(union of postop and its negative-side counterpart -- keeps "
                             "roughly twice the pixels, NOT count-matched with the other "
                             "three), or class-prior (class-conditional null: random tissue "
                             "pixels, same count as postop, drawn from the predicted class's "
                             "average postop mask over the training set). Earlier exploratory modes (abs, positive, negative, "
                             "posplusneg, random-nonpositive, random-unattributed, "
                             "positive-minus-top) were never part of a reported result and "
                             "have been removed; see Radiomics-ROAR-Methodology.md section "
                             "4. Every sign writes to its own retrained_<sign>_p<percent>/ "
                             "directory.")
    parser.add_argument('--roar-map', type=str, default='saliency',
                        choices=['saliency', 'activation', 'occlusion'],
                        help='Which explanation the ROAR selection ranks: saliency (the '
                             'Integrated-Gradients attribution maps, default) or activation '
                             '(the radiomic feature activation maps, RFAM). Everything else '
                             'about the run is identical, so the two are directly comparable. '
                             'Activation runs write to <prefix>_rfam<rank>_<variant>_<sign>_p<percent>/ '
                             'and build train/dev RFAM caches on first use. NOTE that an RFAM '
                             'holds feature VALUES, not signed attributions, and is '
                             'non-negative for most features: the negative-side half of '
                             '"both" (internally, negtop) selects nothing, so both '
                             'degenerates to postop.')
    parser.add_argument('--activation-rank', type=rfam_engine.parse_activation_rank, default=1,
                        metavar='{1,2,3,neg,zero}',
                        help='With --roar-map activation, which feature\'s activation map to '
                             'rank on: 1-3 = the top-3 attributed features (1 = the single most '
                             'attributed, default; caches always hold all three, so switching '
                             'rank costs no recomputation), or a control feature: neg = the most '
                             'negatively attributed, zero = the least valuable (smallest '
                             '|attribution|); both controls are built together. With --step '
                             'metrics, neg/zero computes the metrics of that control map only '
                             '(faithfulness_<variant>_<control>.csv).')
    parser.add_argument('--activation-method', choices=['sliding', 'vuong'], default=None,
                        help="How RFAM local features are taken (config.activation_method, "
                             "default 'sliding'). sliding: a value for every ROI pixel from the "
                             'kernel around it -- the enhanced RFAM. vuong: Vuong et al. 2020 '
                             '(doi:10.3389/fonc.2020.578895) -- non-overlapping patches '
                             '(--vuong-patch-size), patches with few ROI pixels dropped, the '
                             "classifier's own feature definitions, binarised at the training "
                             'median of the global feature. Maps, ROAR/KAR directories and '
                             'metrics files carry the variant (rfam_engine.rfam_variant), so '
                             'both can run against one model.')
    parser.add_argument('--activation-backend', choices=['radiomics_rs', 'pyradiomics'], default=None,
                        help="Sliding-window RFAM implementation (config.activation_backend, "
                             "default 'radiomics_rs'). pyradiomics reproduces result trees made "
                             'before 2026-10-03 (with --activation-bin-width 5).')
    parser.add_argument('--activation-bin-width', type=float, default=None,
                        help='Grey-level bin width of sliding-window RFAMs '
                             '(config.activation_bin_width, default 1 = the classifier\'s levels). '
                             "PyRadiomics' own default of 25 leaves ~10 levels on an 8-bit image "
                             'and typically one level per kernel, which collapses every texture '
                             'feature to a constant and makes the map unrankable. Vuong maps '
                             'always use the classifier\'s levels.')
    parser.add_argument('--activation-kernel-radius', type=int, default=None,
                        help='Kernel radius of sliding-window RFAMs (config.activation_kernel_radius, '
                             'default 3, i.e. 7x7). With the pyradiomics backend a radius of 1 '
                             'returns a map narrower than the image, padded back misaligned.')
    parser.add_argument('--activation-median-threshold', action='store_true',
                        help='Binarise sliding-window RFAMs at the training median of the global '
                             "feature, as Vuong et al. do (config.activation_median_threshold). "
                             'Vuong maps are always binarised.')
    parser.add_argument('--rfam-store', action='store_true',
                        help='Take sliding-window RFAMs from the tree\'s shared map store '
                             '(engines/rfam_store.py, built by experiments/common/build_rfam_store.py) and '
                             'cache each split\'s ranks as references into it (config.rfam_store).')
    parser.add_argument('--vuong-patch-size', type=int, default=None,
                        help="Side of Vuong RFAM patches (config.vuong_patch_size, default 7; the "
                             'paper used 3x3x3 at texture distance 1).')
    parser.add_argument('--vuong-min-roi-fraction', type=float, default=None,
                        help='Vuong patches with a smaller share of ROI pixels are dropped '
                             '(config.vuong_min_roi_fraction, default 1/3 = the paper\'s 9 of 27).')
    parser.add_argument('--occlusion-patch', type=int, default=0,
                        help='Occlusion maps (--step occlusion, --roar-map occlusion): side of '
                             'the square patch removed from the texture computation; 0 = 1/8 '
                             'of the image side.')
    parser.add_argument('--occlusion-stride', type=int, default=0,
                        help='Occlusion maps: step between patch positions; 0 = half the patch.')
    parser.add_argument('--occlusion-workers', type=int, default=8,
                        help='Occlusion maps: CPU threads (radiomics_rs) computing the texture '
                             'matrices of the occluded images.')
    parser.add_argument('--regenerate-saliency', action='store_true',
                        help='Recompute the train/dev/test saliency maps even when cached maps '
                             'exist, overwriting them. For changes to the attribution path '
                             'only: a change to the texture features themselves makes the '
                             'cached features and weights stale too, which the feature '
                             'version check refuses -- run those into a fresh results '
                             'directory instead.')
    parser.add_argument('--randomization-seed', type=int, default=0,
                        help='--step randomization: seed of the random weights.')
    parser.add_argument('--randomization-dir', type=str, default=None,
                        help='--step randomization: where the random-weight test maps go, as '
                             '<dir>/<tree>/<split>/; default <split>/randomization.')
    parser.add_argument('--ris-sigma', type=float, default=10.0,
                        help='Standard deviation, in grey levels, of the rounded Gaussian '
                             'noise the Relative Input Stability metric perturbs inputs with '
                             '(default: 10, large enough to cross most RFAM bins; see '
                             'config.ris_noise_sigma). Only tissue pixels (>0) are perturbed.')
    parser.add_argument('--select-on', choices=['mcc', 'loss'], default='mcc',
                        help="Dev statistic that picks the training checkpoint: 'mcc' "
                             "(highest dev MCC, the default and original behaviour) or "
                             "'loss' (lowest dev cross-entropy). See "
                             "config.selection_criterion.")
    parser.add_argument('--class-weights', choices=['none', 'balanced'], default='none',
                        help="Class weighting of the training loss: 'none' (default, the "
                             "original unweighted cross-entropy) or 'balanced' (inverse "
                             "class frequency over the training indices). See "
                             "config.class_weighting.")
    parser.add_argument('--warmup-epochs', type=int, default=0,
                        help='Epochs to train before checkpoint selection and early-stopping '
                             'patience begin (default 0 = original behaviour). See '
                             'config.warmup_epochs.')
    parser.add_argument('--learning-rate', type=float, default=1e-4,
                        help='Adam learning rate of every training this invocation runs '
                             '(default 1e-4, the original value). See config.learning_rate.')
    parser.add_argument('--srfamap-metrics-only', action='store_true',
                        help='--step metrics: the SRFAMap metrics alone, no RFAM, to faithfulness_smm.csv.')
    parser.add_argument('--share-attributions', action='store_true',
                        help='Give each pixel its share of a texture-matrix cell attribution instead of '
                             'the whole cell, so frequent cells are not multiplied by their count. '
                             'Off in all reported maps. Recorded in the meta file of the map.')
    parser.add_argument('--grey-levels', type=int, default=256,
                        help='Quantise tissue intensities 1..255 to 1..N equal-width levels '
                             'before every texture computation (default 256 = raw 8-bit, '
                             'unchanged). See config.grey_levels.')
    parser.add_argument('--glszm-max-size', type=int, default=0,
                        help='Zone-size columns of the classifier GLSZM; larger zones are '
                             'clipped into the last one (default 0 = the image width, the '
                             'original). See config.glszm_max_size.')
    parser.add_argument('--isolate-feature', type=str, default=None,
                        help='Global feature index SRFAMap attributes through alone, or rank1 for '
                             'each explained image\'s own RFAM rank-1 feature: the other '
                             'features stay at the image\'s own values, so the map is that '
                             'feature\'s texture matrix only. Needs --saliency-batch-size 1. '
                             'Recorded in the meta file of the map. See config.isolate_feature.')
    parser.add_argument('--randomize-weights', type=str, default=None,
                        help='Random-weight SRFAMap maps for KAR/ROAR (model randomisation): split '
                             '(a seed of its own per split) or an int seed. The trained model '
                             'predicts the labels, its weights are re-initialised in memory and '
                             'the maps are built with the random model; nothing is trained and '
                             'weights.pth is not written. Recorded in the meta file of the map. '
                             'See config.randomize_weights.')
    parser.add_argument('--train-folds', type=int, default=config.train_folds,
                        help='Folds of the train/dev pool every training runs on, keeping the '
                             'model of the fold with the lowest dev loss (default '
                             f'{config.train_folds}). --select-on, --warmup-epochs and '
                             '--snapshot-epoch then have no effect. 0 trains on one train/dev '
                             'split, as every tree before 2026-11-07: retrains in such a tree '
                             'need 0. See config.train_folds.')
    parser.add_argument('--snapshot-epoch', type=int, default=0,
                        help='Epoch inside the warm-up whose model is kept as a candidate '
                             'checkpoint whatever its dev score; later epochs must beat it '
                             '(default 0 = none). Must not exceed --warmup-epochs.')
    parser.add_argument('--roar-percent', type=float, default=30,
                        help='Share of the attributed pixels ROAR removes, in percent '
                             '(default: 30). Ranked over the non-zero attributions, so 30 '
                             'means the top 30%% of attributed pixels. 100 removes every '
                             'attributed pixel of the chosen sign. Results go to '
                             'retrained_<sign>_p<percent>/.')
    parser.add_argument('--roar-invert', action='store_true',
                        help='Keep-and-retrain: remove everything EXCEPT the selected pixels '
                             'instead of removing the selection. Combined with --roar-sign '
                             'postop --roar-percent 100 this keeps only positively '
                             'attributed pixels. Results go to keep_<sign>_p<percent>/.')
    parser.add_argument('--roar-only', action='store_true',
                        help='Re-run only the ROAR step on top of an existing run: the base '
                             'model is loaded from its cached weights and the ranking maps '
                             '(see --roar-map) from their cache, and the '
                             'visualization/faithfulness '
                             'metrics are skipped. Implies --skip-saliency-generation and '
                             '--skip-metrics. Useful for evaluating another --roar-sign.')
    parser.add_argument('--train-attempt', type=int, default=0,
                        help='Re-run number of the training this invocation performs (the '
                             'base model, or with --roar-only the retrain). Every training '
                             'is seeded from <dataset>/<split>[/<condition>] and this number, '
                             'so a re-run with a new attempt draws a new, still reproducible, '
                             'initialisation; 0 is the first run.')
    parser.add_argument('--skip-metrics', action='store_true',
                        help='Skip activation map generation, visualization, and faithfulness '
                             'metric computation.')
    parser.add_argument('--step', type=str, default=None,
                        choices=['features', 'train', 'predict', 'saliency', 'randomization', 'occlusion', 'rfam', 'metrics', 'roar',
                                 'kar'],
                        help='Run only this pipeline step against an existing --resultdir '
                             'model_path instead of the full pipeline, loading whatever that '
                             'step needs from cache (an existing base model for every step '
                             'except features/train). Useful for ad-hoc single-condition '
                             're-runs without recomputing everything upstream.')
    args = parser.parse_args()
    config.device = torch.device('cpu' if args.device < 0 else f'cuda:{args.device}')
    config.mlp_hidden_size = args.hidden_size
    config.mlp_hidden_layers = args.hidden_layers
    config.mlp_dropout = args.dropout
    config.train_batch_size = args.batch_size
    rfam_engine.configure(method=args.activation_method, backend=args.activation_backend,
                          bin_width=args.activation_bin_width, kernel_radius=args.activation_kernel_radius,
                          median_threshold=args.activation_median_threshold or None,
                          patch_size=args.vuong_patch_size, min_roi_fraction=args.vuong_min_roi_fraction)
    print(f'RFAM variant: {config.activation_method} '
          f'({rfam_engine.rfam_variant() or "legacy pyradiomics"})')
    config.rfam_store = bool(args.rfam_store)
    config.ris_noise_sigma = args.ris_sigma
    config.selection_criterion = args.select_on
    config.class_weighting = args.class_weights
    config.warmup_epochs = args.warmup_epochs
    config.learning_rate = args.learning_rate
    config.grey_levels = args.grey_levels
    if args.glszm_max_size < 0:
        raise ValueError(f'--glszm-max-size must be >= 0; got {args.glszm_max_size}.')
    config.glszm_max_size = args.glszm_max_size
    if args.isolate_feature is not None and args.saliency_batch_size != 1:
        raise ValueError('--isolate-feature needs --saliency-batch-size 1 (the held features '
                         'are one image\'s own).')
    config.isolate_feature = (None if args.isolate_feature is None else
                              'rank1' if args.isolate_feature == 'rank1' else int(args.isolate_feature))
    if args.randomize_weights is not None and args.randomize_weights != 'split':
        int(args.randomize_weights)   # 'split' or an int seed; anything else fails here
    config.randomize_weights = (None if args.randomize_weights is None else
                                'split' if args.randomize_weights == 'split' else int(args.randomize_weights))
    config.snapshot_epoch = args.snapshot_epoch
    if args.train_folds == 1 or args.train_folds < 0:
        raise ValueError(f'--train-folds must be 0 or at least 2; got {args.train_folds}.')
    if args.train_folds and args.official_splits:
        raise ValueError('--official-splits keeps the shipped train/dev division, which folds '
                         'would discard: pass --train-folds 0 with it.')
    config.train_folds = args.train_folds
    if args.pool_splits and args.official_splits:
        raise ValueError('--pool-splits and --official-splits are mutually exclusive: '
                         'pooling discards the shipped division that --official-splits '
                         'reproduces.')
    if args.resample_heldout:
        if args.official_splits:
            raise ValueError('--resample-heldout and --official-splits are mutually '
                             'exclusive: the official test split is shipped, not drawn.')
        if not heldout_is_drawn(args.datasetname, args.pool_splits):
            raise ValueError(f'--resample-heldout is not defined for dataset '
                             f'{args.datasetname}: its held-out test set is shipped, so '
                             f'there is nothing to redraw.')

    def load_split(heldout_seed):
        (train_dev_images, train_dev_labels, heldout_test_images, heldout_test_labels,
         heldout_test_ids, train_dev_groups) = \
            load_dataset_with_heldout_test(args.datasetname, args.datapath,
                                           heldout_seed=heldout_seed,
                                           pool_splits=args.pool_splits,
                                           pool_subsample=args.subsample if args.pool_splits else 0,
                                           pool_balance=args.balance_labels)
        if train_dev_groups is not None:
            print(f'patient-grouped split: {np.unique(train_dev_groups).size} distinct '
                  f'groups in train/dev pool (no group appears in the held-out test set)')
        if args.subsample and args.pool_splits:
            # cut once from the pool before the held-out draw (data.datasets.load_dataset_with_heldout_test)
            print(f'pool subsampled to {args.subsample} (balanced={args.balance_labels}) before the held-out draw: '
                  f'train_dev={train_dev_images.shape[0]} test={heldout_test_images.shape[0]} '
                  f'train_dev per class={np.bincount(train_dev_labels.reshape(-1)).tolist()} '
                  f'test per class={np.bincount(heldout_test_labels.reshape(-1)).tolist()}')
        elif args.subsample:
            (train_dev_images, train_dev_labels, heldout_test_images, heldout_test_labels,
             heldout_test_ids, train_dev_groups) = subsample_loaded_dataset(
                    train_dev_images, train_dev_labels, heldout_test_images,
                    heldout_test_labels, heldout_test_ids, args.subsample,
                    balance=args.balance_labels, train_dev_groups=train_dev_groups)
            counts = np.bincount(train_dev_labels.reshape(-1))
            print(f'subsampled to {args.subsample} '
                  f'(balanced={args.balance_labels}): '
                  f'train_dev={train_dev_images.shape[0]} '
                  f'test={heldout_test_images.shape[0]} '
                  f'train_dev per class={counts.tolist()}')
        if config.grey_levels != 256:
            train_dev_images = quantise_grey_levels(train_dev_images, config.grey_levels)
            heldout_test_images = quantise_grey_levels(heldout_test_images, config.grey_levels)
            print(f'grey levels quantised to {config.grey_levels}')
        print(f'heldout_seed={heldout_seed}')
        print(train_dev_images.shape)
        print(train_dev_labels.shape)
        print(heldout_test_images.shape)
        print(heldout_test_labels.shape)
        config.image_max_width = train_dev_images.shape[1]
        return (train_dev_images, train_dev_labels, heldout_test_images,
                heldout_test_labels, heldout_test_ids, train_dev_groups)

    if not args.resample_heldout:
        loaded = load_split(0)
    dev_size_within_train_dev = 15 / 85

    # By default one held-out test set is created and only the train/dev pool is resplit
    # per iteration; --resample-heldout redraws the held-out set too, seeded by the
    # iteration so every stage invoked for this split sees the same test set.
    for iteration in range(args.begin, args.end):
        if args.resample_heldout:
            loaded = load_split(iteration)
        (train_dev_images, train_dev_labels, heldout_test_images, heldout_test_labels,
         heldout_test_ids, train_dev_groups) = loaded
        train_dev_indices = np.arange(train_dev_images.shape[0])
        if args.official_splits:
            # train_dev_images is the dataset's train split followed by its val split,
            # so the published boundary is a straight cut rather than a resample.
            n_train = official_train_size(args.datasetname)
            if n_train is None:
                raise ValueError(
                    f'--official-splits is not defined for dataset {args.datasetname}')
            indices_train = train_dev_indices[:n_train]
            indices_dev = train_dev_indices[n_train:]
            print(f'official splits: train={indices_train.size} dev={indices_dev.size} '
                  f'test={heldout_test_images.shape[0]}')
        elif train_dev_groups is not None:
            # Patient-grouped: the same technique used for the held-out test set, so a
            # patient present in this iteration's train split never also appears in its
            # dev split. Without this, the group-aware test split above would remove
            # test-time leakage but leave train/dev leakage in its place.
            flat_labels = train_dev_labels.reshape(-1)
            unique_groups, first_seen = np.unique(train_dev_groups, return_index=True)
            group_labels = flat_labels[first_seen]
            train_groups_u, dev_groups_u = train_test_split(
                unique_groups,
                test_size=dev_size_within_train_dev,
                random_state=iteration,
                stratify=group_labels,
            )
            is_dev = np.isin(train_dev_groups, dev_groups_u)
            indices_train = train_dev_indices[~is_dev]
            indices_dev = train_dev_indices[is_dev]
        else:
            indices_train, indices_dev, _, _ = train_test_split(
                train_dev_indices, train_dev_labels,
                test_size=dev_size_within_train_dev,
                random_state=iteration,
                stratify=train_dev_labels.reshape(-1)
            )

        result_dir = f'{args.resultdir}/{iteration}'
        os.makedirs(result_dir, exist_ok=True)

        common_kwargs = dict(
            test_ids=heldout_test_ids,
            groups=train_dev_groups,
            alpha=args.alpha, delta=args.delta, omit_zeros=args.omitzeros,
            skip_training=args.skiptraining, model_type_name=args.model,
            saliency_batch_size=args.saliency_batch_size,
            saliency_n_steps=args.saliency_n_steps,
            attribution_mode=args.attribution_mode,
            ig_baseline=args.ig_baseline,
            srfamap_metrics_only=args.srfamap_metrics_only,
            eg_samples=args.eg_samples,
            eg_baseline_offset=args.eg_baseline_offset,
            share_attributions=args.share_attributions,
            eg_baseline_pool=args.eg_baseline_pool,
            eg_baseline_chunk=args.eg_baseline_chunk,
            completeness_sample=args.completeness_sample,
            profile_saliency=args.profile_saliency,
            run_saliency=not args.skip_saliency_generation,
            regenerate_saliency=args.regenerate_saliency,
            occlusion_patch=args.occlusion_patch,
            occlusion_stride=args.occlusion_stride,
            occlusion_workers=args.occlusion_workers,
            randomization_seed=args.randomization_seed,
            randomization_dir=args.randomization_dir,
            run_roar=not args.skip_roar,
            roar_sign=args.roar_sign,
            roar_map=args.roar_map,
            activation_rank=args.activation_rank,
            roar_percent=args.roar_percent,
            roar_invert=args.roar_invert,
            random_seed=iteration,
            train_attempt=args.train_attempt,
            roar_only=args.roar_only,
            run_metrics=not args.skip_metrics)

        if args.step:
            run_single_step(args.step, train_dev_images, train_dev_labels,
                            indices_train, indices_dev, heldout_test_images,
                            heldout_test_labels, config.device, result_dir,
                            **common_kwargs)
        else:
            run_experiment(train_dev_images, train_dev_labels, indices_train, indices_dev,
                           heldout_test_images, heldout_test_labels, config.device,
                           result_dir, **common_kwargs)
