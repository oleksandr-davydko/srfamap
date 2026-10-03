#!/bin/bash
# Re-seed audit for one split: was a low test MCC the result of a poor initialisation?
#
# Every training of the split whose test MCC is <= THRESH is retrained ATTEMPTS more
# times, each on its own reproducible seed (--train-attempt k), and the new runs are
# RECORDED next to -- never instead of -- the original. Nothing is selected: the
# original tree stays the result, and reseed_summary.py compares the original score
# with the spread over fresh seeds. If the re-seeds land clearly higher, the low score
# was an init draw; if they stay low, it is the data/test draw.
#
# Re-seeding only low scorers would show an improvement by regression to the mean even
# if init did not matter, so the audit also re-seeds a fixed ~1-in-CONTROL_EVERY sample
# of conditions ABOVE the threshold (chosen by a hash of split/condition, not by score)
# and, with BASE_ALL=1, every base model -- the ordinary seed-to-seed spread the low
# scorers are then compared against.
#
# The original tree is read only. Each attempt k gets its own mirror:
#   base_a<k>/<dataset>/<split>/             base model retrained from the cached features
#   cond_a<k>/<dataset>/<split>/<condition>/ retrain against the ORIGINAL base model
# The mirrors symlink the original feature caches (and, for conditions, the original
# base weights and ranking maps), so a condition re-run masks exactly the same pixels
# with exactly the same maps; only the training seed differs.
#
# Usage: reseed_unit.sh <split>
set -u

SPLIT="${1:?split index}"

REPO="${REPO:-$HOME/srfamap_seed}"
DATASET="${DATASET:-liver}"
DN="${DN:-liver_fatty}"
SRC="${SRC:-$HOME/results_${DATASET}_v2}"
OUT="${OUT:-$HOME/results_${DATASET}_v2_reseed}"
PY="${PY:-$HOME/miniconda3/envs/aicl6env/bin/python}"
DATA="${DATA:-$HOME/image_processing/datasets}"
GPU="${GPU:-1}"
SALIENCY_BATCH="${SALIENCY_BATCH:-1}"
HIDDEN="${HIDDEN:-128}"
LAYERS="${LAYERS:-4}"
BATCH="${BATCH:-60}"
THRESH="${THRESH:-0.3}"
ATTEMPTS="${ATTEMPTS:-1 2}"
CONTROL_EVERY="${CONTROL_EVERY:-10}"
BASE_ALL="${BASE_ALL:-1}"
# Must match the original run (e.g. --resample-heldout), or the re-runs train and test
# on different images than the results they are compared with.
EXTRA_ARGS="${EXTRA_ARGS:-}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

src="$SRC/$DATASET/$SPLIT"
TAG="reseed_${DATASET}_$SPLIT"
LOGDIR="$REPO/logs_grid"
mkdir -p "$LOGDIR"
LOG="$LOGDIR/${TAG}.log"
RUNLOG="$LOGDIR/${TAG}_run.log"

say() { echo "[$TAG] $*" | tee -a "$LOG"; }
mark() { printf '\n===== %s | %s =====\n' "$(date '+%F %T')" "$1" >> "$RUNLOG"; }
mcc_of() { "$PY" -c "import json,sys;print(round(json.load(open(sys.argv[1]))['mcc'],4))" "$1" 2>/dev/null; }
is_low() { awk -v m="$1" -v t="$THRESH" 'BEGIN{exit !(m != "" && m+0 <= t+0)}'; }
is_control() { [ $(( $(printf '%s' "$SPLIT/$1" | cksum | cut -d' ' -f1) % CONTROL_EVERY )) -eq 0 ]; }

CACHES="features_cache.pt test_features_cache.pt mean_cache.pt std_cache.pt feature_version.json"
link_base() {   # $1 mirror split dir, $2 = with_model to also link base weights + maps
    mkdir -p "$1"
    for f in $CACHES; do ln -sfn "$src/$f" "$1/$f"; done
    if [ "$2" = with_model ]; then
        ln -sfn "$src/weights.pth" "$1/weights.pth"
        ln -sfn "$src/maps" "$1/maps"
    fi
}

# keep_/retrained_[rfam<r>_]<sign>_p<share>  ->  CLI flags
cond_args() {
    local n="$1" inv="" map="" rest
    case "$n" in
        keep_*) inv="--roar-invert"; rest="${n#keep_}" ;;
        retrained_*) rest="${n#retrained_}" ;;
        *) return 1 ;;
    esac
    case "$rest" in
        rfam[1-9]_*) map="--roar-map activation --activation-rank ${rest:4:1}"; rest="${rest#rfam?_}" ;;
    esac
    echo "$map --roar-sign ${rest%_p*} --roar-percent ${rest##*_p} $inv"
}

cli() {   # $1 results root, rest: extra flags
    local root="$1"; shift
    "$PY" statistical_radiomics_saliency_maps.py -b "$SPLIT" -e $((SPLIT+1)) -d "$GPU" \
        -dt "$DATA" -dn "$DN" -r "$root" -m mlp \
        --hidden-size "$HIDDEN" --hidden-layers "$LAYERS" --batch-size "$BATCH" \
        --saliency-batch-size "$SALIENCY_BATCH" "$@" $EXTRA_ARGS >> "$RUNLOG" 2>&1
}

cd "$REPO" || exit 1
[ -f "$src/weights.pth" ] || { say "SKIP - no base model in $src"; exit 0; }
say "$(date '+%F %T') start - thresh=$THRESH attempts=[$ATTEMPTS] control=1/$CONTROL_EVERY gpu=$GPU src=$src -> $OUT"

# ---- base model: training only (--step train), from the original feature caches ----
bt=$(mcc_of "$src/test.json")
if is_low "$bt" || [ "$BASE_ALL" = "1" ]; then
    for k in $ATTEMPTS; do
        d="$OUT/base_a$k/$DATASET/$SPLIT"
        [ -f "$d/test.json" ] && continue
        link_base "$d" no_model
        mark "RESEED base attempt $k"
        if cli "$OUT/base_a$k/$DATASET" --step train --train-attempt "$k"; then
            say "base a$k test=$(mcc_of "$d/test.json") (original $bt)"
        else
            say "FAIL base a$k"; tail -8 "$RUNLOG" | sed "s/^/[$TAG]     /"
        fi
    done
fi

# ---- retrain conditions: low scorers + the control sample, against the ORIGINAL base ----
n_low=0; n_ctl=0
for c in "$src"/keep_* "$src"/retrained_*; do
    [ -f "$c/test.json" ] || continue
    name=$(basename "$c")
    m=$(mcc_of "$c/test.json")
    if is_low "$m"; then n_low=$((n_low+1)); elif is_control "$name"; then n_ctl=$((n_ctl+1)); else continue; fi
    args=$(cond_args "$name") || { say "SKIP $name: unrecognised condition name"; continue; }
    for k in $ATTEMPTS; do
        base="$OUT/cond_a$k/$DATASET/$SPLIT"
        out="$base/$name"
        [ -f "$out/test.json" ] && continue
        [ -d "$out" ] && rm -rf "$out"
        link_base "$base" with_model
        t0=$(date +%s)
        mark "RESEED $name attempt $k"
        # shellcheck disable=SC2086
        if cli "$OUT/cond_a$k/$DATASET" --roar-only $args --train-attempt "$k"; then
            if tail -200 "$RUNLOG" | grep -q 'no epoch improved'; then
                echo '{"collapsed": true, "reason": "no epoch improved during retraining"}' \
                    > "$out/collapse.json"
            fi
            rm -rf "$out/modified_train_dev_images" "$out/modified_test_images"
            rm -f "$out"/*.npy "$out"/*.pt "$out"/*.pth
            say "  $name a$k test=$(mcc_of "$out/test.json") (original $m) ($(( $(date +%s)-t0 ))s)"
        else
            say "  FAIL $name a$k"; tail -8 "$RUNLOG" | sed "s/^/[$TAG]     /"
            if tail -200 "$RUNLOG" | grep -qE 'MemoryError|CUDA out of memory'; then
                say "ABORT unit: out of memory - reduce WORKERS and rerun"
                exit 3
            fi
        fi
    done
done
say "$(date '+%F %T') UNIT DONE - low=$n_low control=$n_ctl"
