#!/bin/bash
# GLSZM zone-size clipping check (zones of 64+ px kept at their true size) over BloodMNIST cv5 splits, one after another on one GPU.
#   bash experiments/diagnostics/glszm_unclipped_run.sh <gpu> "<splits>" [n_images]
# Reads $SRFAMAP_RESULTS/bloodmnist_pool_gl64 (default <repo>/results) and datasets from $SRFAMAP_DATA
# (default <repo>/datasets); $PYTHON is the interpreter (default python).
# Copies each split's trained model into $SRFAMAP_RESULTS/robustness_checks/glszm_unclipped/trees (the result tree
# is only read), runs glszm_unclipped.py split with the reported map jobs' CLI arguments, then aggregates.
set -u
GPU=$1; SPLITS=$2; NIMG=${3:-50}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
PY=${PYTHON:-python}
RESULTS=${SRFAMAP_RESULTS:-$REPO/results}
DATA=${SRFAMAP_DATA:-$REPO/datasets}
SRC=$RESULTS/bloodmnist_pool_gl64
ROOT=$RESULTS/robustness_checks/glszm_unclipped
TREE=$ROOT/trees/bloodmnist_pool_gl64
mkdir -p $ROOT/logs
for s in $SPLITS; do
  if [ -f $ROOT/splits/$s/split.json ]; then echo "split $s done already"; continue; fi
  mkdir -p $TREE/$s/maps
  # folds.json: the chosen inner fold's train rows; without it the CLI keeps its default rows and
  # draws other stratified references (maps then differ from the stored ones by up to ~0.7 of max)
  for f in weights.pth test.json validation.json seed.json feature_version.json features_cache.pt \
           test_features_cache.pt mean_cache.pt std_cache.pt folds.json; do cp -p $SRC/$s/$f $TREE/$s/; done
  echo "$(date) START split $s gpu $GPU" >> $ROOT/logs/run.log
  (cd "$REPO" && CUDA_VISIBLE_DEVICES=$GPU $PY -m experiments.diagnostics.glszm_unclipped split --out $ROOT/splits/$s \
      --reported $SRC/$s/maps/test_saliency_raw.npy --split $s --n-images $NIMG --sample-seed 0 --engine-check 3 -- \
      -b $s -e $((s + 1)) -d 0 -dt $DATA -dn medmnist_blood -r $TREE -m mlp \
      --hidden-size 128 --hidden-layers 4 --batch-size 60 --saliency-batch-size 1 --step saliency \
      --regenerate-saliency --completeness-sample 64 --dropout 0.5 --train-attempt 2 --pool-splits \
      --resample-heldout --subsample 4000 --balance-labels --attribution-mode logit --grey-levels 64 \
      --ig-baseline stratified --share-attributions --eg-baseline-chunk 1 --activation-bin-width 1) > $ROOT/logs/split_$s.log 2>&1
  rc=$?   # before $(date), which resets $?
  echo "$(date) END split $s rc $rc" >> $ROOT/logs/run.log
done
(cd "$REPO" && $PY -m experiments.diagnostics.glszm_unclipped aggregate --out $ROOT) > $ROOT/logs/aggregate.log 2>&1
rc=$?
echo "$(date) aggregated rc $rc" >> $ROOT/logs/run.log
