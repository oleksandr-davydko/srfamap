#!/bin/bash
# Same cleanup as experiments/common/pipeline.py tidy_condition, for one finished KAR condition dir.
# usage: tidy.sh <condition dir> <job log>
d=$1; log=$2
[ -f "$d/test.json" ] || { echo "tidy: no $d/test.json, nothing removed" >&2; exit 1; }
if tail -c 20000 "$log" | grep -q 'no epoch improved'; then
  echo '{"collapsed": true, "reason": "no epoch improved during retraining"}' > "$d/collapse.json"
fi
rm -rf "$d/modified_train_dev_images" "$d/modified_test_images"
rm -f "$d"/*.npy "$d"/*.pt "$d"/*.pth
