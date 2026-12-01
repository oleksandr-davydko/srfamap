#!/bin/bash
# Run job chains from a queue file (one chain per line, {gpu} placeholder).
# Line j goes to GPU gpus[j mod n]; each GPU runs up to <slots> chains at once.
# usage: runner.sh <queue file> <gpus, e.g. 0,1> <slots per gpu>
# Start detached: setsid nohup bash experiments/common/runner.sh q.txt 0 1 > /dev/null 2>&1 &
# Logs go to $SRFAMAP_RESULTS/robustness_checks/logs (default <repository>/results/...).
q=$1; IFS=, read -ra G <<< "$2"; k=${3:-1}
name=$(basename "$q" .txt)
REPO=$(cd "$(dirname "$0")/../.." && pwd)
LOGS=${SRFAMAP_RESULTS:-$REPO/results}/robustness_checks/logs
log=$LOGS/runner_$name.log
mkdir -p "$LOGS"
n=${#G[@]}
run_one() {   # $1 = line number, $2 = chain
  echo "$(date '+%F %T') START $1" >> "$log"
  bash -c "$2"
  echo "$(date '+%F %T') END $1 rc=$?" >> "$log"
}
export -f run_one; export log
echo "$(date '+%F %T') runner $q gpus=$2 slots=$k pid=$$" >> "$log"
for i in "${!G[@]}"; do
  g=${G[$i]}
  awk -v n="$n" -v i="$i" '(NR-1)%n==i {print NR " ::: " $0}' "$q" | sed "s/{gpu}/$g/g" |
    xargs -d '\n' -P "$k" -I LINE bash -c 'l="LINE"; run_one "${l%% ::: *}" "${l#* ::: }"' &
done
wait
echo "$(date '+%F %T') runner done" >> "$log"
