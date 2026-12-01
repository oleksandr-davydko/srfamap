#!/bin/bash
# BloodMNIST split 0 retrained on the full GLSZM (--glszm-max-size 4096), 20 test maps, vs the reported maps.
#   bash experiments/diagnostics/glszm_full_run.sh <gpu> [n_images]
# Paths as in glszm_unclipped_run.sh: $SRFAMAP_RESULTS (default <repo>/results), $SRFAMAP_DATA (default
# <repo>/datasets), $PYTHON (default python).
# 1. maps on the reported model (the copy in $SRFAMAP_RESULTS/robustness_checks/glszm_unclipped/trees, with
#    folds.json): reproduction check against the stored maps + today's time per image on this GPU;
# 2. retrain (--step train) into a fresh tree named bloodmnist_pool_gl64 (the seed key is <tree>/<split>);
# 3. maps on the retrained model; 4. compare.
set -u
GPU=$1; NIMG=${2:-20}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
PY=${PYTHON:-python}
RESULTS=${SRFAMAP_RESULTS:-$REPO/results}
DATA=${SRFAMAP_DATA:-$REPO/datasets}
WORK=$RESULTS/robustness_checks
ROOT=$WORK/glszm_full
SRC=$RESULTS/bloodmnist_pool_gl64/0
OLD_TREE=$WORK/glszm_unclipped/trees/bloodmnist_pool_gl64
NEW_TREE=$ROOT/trees/bloodmnist_pool_gl64
mkdir -p $ROOT/logs $NEW_TREE
COMMON="-b 0 -e 1 -d 0 -dt $DATA -dn medmnist_blood -m mlp --hidden-size 128 \
  --hidden-layers 4 --batch-size 60 --saliency-batch-size 1 --skip-roar --skip-metrics --completeness-sample 64 \
  --dropout 0.5 --train-attempt 2 --pool-splits --resample-heldout --subsample 4000 --balance-labels \
  --attribution-mode logit --grey-levels 64 --ig-baseline stratified --share-attributions --eg-baseline-chunk 1 \
  --activation-bin-width 1"
log() { echo "$(date '+%F %T') $*" >> $ROOT/logs/run.log; }
export CUDA_VISIBLE_DEVICES=$GPU

if [ ! -f $ROOT/old/maps.json ]; then
  log "START old maps gpu $GPU"
  (cd "$REPO" && $PY -m experiments.diagnostics.glszm_full maps --out $ROOT/old --n-images $NIMG --sample-seed 0 \
      --reported $SRC/maps/test_saliency_raw.npy -- $COMMON -r $OLD_TREE --step saliency --regenerate-saliency) \
      > $ROOT/logs/old_maps.log 2>&1
  rc=$?; log "END old maps rc $rc"; [ $rc -eq 0 ] || exit $rc
fi
if [ ! -f $NEW_TREE/0/weights.pth ]; then
  log "START train"
  t0=$(date +%s)
  (cd "$REPO" && $PY statistical_radiomics_saliency_maps.py $COMMON -r $NEW_TREE \
      --glszm-max-size 4096 --step train) > $ROOT/logs/train.log 2>&1
  rc=$?; log "END train rc $rc wall $(( $(date +%s) - t0 ))s"; [ $rc -eq 0 ] || exit $rc
fi
if [ ! -f $ROOT/new/maps.json ]; then
  log "START new maps"
  (cd "$REPO" && $PY -m experiments.diagnostics.glszm_full maps --out $ROOT/new --n-images $NIMG --sample-seed 0 \
      -- $COMMON -r $NEW_TREE --glszm-max-size 4096 --step saliency --regenerate-saliency) > $ROOT/logs/new_maps.log 2>&1
  rc=$?; log "END new maps rc $rc"; [ $rc -eq 0 ] || exit $rc
fi
(cd "$REPO" && $PY -m experiments.diagnostics.glszm_full compare --old $ROOT/old --new $ROOT/new \
    --reported $SRC/maps/test_saliency_raw.npy --out $ROOT) > $ROOT/logs/compare.log 2>&1
rc=$?; log "compare rc $rc"
