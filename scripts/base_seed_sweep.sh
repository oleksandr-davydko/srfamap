#!/bin/bash
# Seed sweep of BASE models only: retrain each split's base model on several seeds under
# one checkpoint-selection criterion, from the cached features of an existing tree.
#
# Measures training randomness without touching the source tree: every run lands in
#   $OUT/<criterion>_a<k>/<dataset>/<split>/
# whose feature caches are symlinks into $SRC. --step train trains and evaluates only
# (no saliency maps), about a minute per run. Attempt k gives the same seed under every
# criterion (the seed depends on '<dataset>/<split>' and k only), so the criteria are
# compared on identical initial weights and dropout sequences.
#
# Usage: CRITERION=loss [CLASS_WEIGHTS=balanced] [WARMUP=80] [DROPOUT=0.5] [SNAPSHOT=40] \
#            ATTEMPTS="1 2 3 4 5" \
#            base_seed_sweep.sh <split> [<split> ...]
set -u

REPO="${REPO:-$HOME/srfamap}"
DATASET="${DATASET:-liver}"
DN="${DN:-liver_fatty}"
SRC="${SRC:-$HOME/results_${DATASET}_v2}"
OUT="${OUT:-$HOME/results_${DATASET}_v2_seedsweep}"
CRITERION="${CRITERION:-loss}"
# none | balanced; a weighted sweep is tagged <criterion>_bal so it never mixes with an
# unweighted one.
CLASS_WEIGHTS="${CLASS_WEIGHTS:-none}"
TAG="$CRITERION"; [ "$CLASS_WEIGHTS" = none ] || TAG="${CRITERION}_bal"
# Epochs before selection/patience start; a non-zero warm-up is tagged _w<N>.
WARMUP="${WARMUP:-0}"
[ "$WARMUP" = 0 ] || TAG="${TAG}_w${WARMUP}"
# MLP dropout; anything but the default 0.2 is tagged _d<percent> (0.5 -> _d50).
DROPOUT="${DROPOUT:-0.2}"
[ "$DROPOUT" = 0.2 ] || TAG="${TAG}_d$(awk -v d="$DROPOUT" 'BEGIN{printf "%d", d*100+0.5}')"
# Warm-up snapshot candidate epoch; non-zero is tagged _s<N>.
SNAPSHOT="${SNAPSHOT:-0}"
[ "$SNAPSHOT" = 0 ] || TAG="${TAG}_s${SNAPSHOT}"
ATTEMPTS="${ATTEMPTS:-1 2 3 4 5}"
PY="${PY:-$HOME/miniconda3/envs/aicl6env/bin/python}"
DATA="${DATA:-$HOME/image_processing/datasets}"
GPU="${GPU:-1}"
HIDDEN="${HIDDEN:-128}"
LAYERS="${LAYERS:-4}"
BATCH="${BATCH:-60}"
# Must match the source tree's run (e.g. --resample-heldout) so the same images are used.
EXTRA_ARGS="${EXTRA_ARGS:-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

CACHES="features_cache.pt test_features_cache.pt mean_cache.pt std_cache.pt feature_version.json"
LOGDIR="$REPO/logs_grid"
mkdir -p "$LOGDIR"
cd "$REPO" || exit 1

for split in "$@"; do
    src="$SRC/$DATASET/$split"
    # One log per variant: sweeps of different variants run concurrently on the same
    # splits, and a shared log interleaves their lines beyond parsing.
    RUNLOG="$LOGDIR/seedsweep_${DATASET}_${TAG}_${split}_run.log"
    for k in $ATTEMPTS; do
        root="$OUT/${TAG}_a$k/$DATASET"
        d="$root/$split"
        [ -f "$d/test.json" ] && continue
        mkdir -p "$d"
        for f in $CACHES; do ln -sfn "$src/$f" "$d/$f"; done
        printf '\n===== %s | %s attempt %s =====\n' "$(date '+%F %T')" "$TAG" "$k" >> "$RUNLOG"
        # shellcheck disable=SC2086
        if "$PY" statistical_radiomics_saliency_maps.py -b "$split" -e $((split+1)) -d "$GPU" \
            -dt "$DATA" -dn "$DN" -r "$root" -m mlp \
            --hidden-size "$HIDDEN" --hidden-layers "$LAYERS" --batch-size "$BATCH" \
            --step train --train-attempt "$k" --select-on "$CRITERION" \
            --class-weights "$CLASS_WEIGHTS" --warmup-epochs "$WARMUP" --dropout "$DROPOUT" \
            --snapshot-epoch "$SNAPSHOT" \
            $EXTRA_ARGS \
            >> "$RUNLOG" 2>&1; then
            echo "[seedsweep_${DATASET}_$split] $TAG a$k done"
        else
            echo "[seedsweep_${DATASET}_$split] $TAG a$k FAIL"
        fi
    done
done
