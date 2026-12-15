#!/usr/bin/env bash
# Run a list of training jobs, N at a time, skipping any whose metrics.json already exists.
#
#   bash scripts/run_queue.sh                         # scripts/jobs/next.txt, 2 parallel jobs
#   JOBS=scripts/jobs/next.txt PARALLEL=1 bash scripts/run_queue.sh
#   OUT=results/pre_onset PY=.venv/bin/python bash scripts/run_queue.sh
#
# Job file: one job per line, "name | config | seed | overrides", '#' starts a comment.
# Lines are started in file order, so put the most important runs first.
# Logs: $OUT/logs/<name>_seed<k>.log. Progress: $OUT/logs/queue.log.
set -euo pipefail
cd "$(dirname "$0")/.."
export PY=${PY:-python}
export OUT=${OUT:-results/pre_onset}
JOBS=${JOBS:-scripts/jobs/pre_onset.txt}
PARALLEL=${PARALLEL:-2}
export MIN_FREE_GB=${MIN_FREE_GB:-2}   # do not start a run with less free disk than this (swap needs room too)
mkdir -p "$OUT/logs"

run_one() {
  IFS='|' read -r name cfg seed overrides <<< "$1"
  name=$(echo "$name" | xargs); cfg=$(echo "$cfg" | xargs); seed=$(echo "$seed" | xargs)
  overrides=$(echo "$overrides" | xargs)
  if [ -f "$OUT/$name/seed$seed/metrics.json" ]; then
    echo "$(date '+%F %T') skip  $name seed $seed (done)" >> "$OUT/logs/queue.log"; return 0
  fi
  if pgrep -f -- "--seed $seed --name $name " > /dev/null; then
    echo "$(date '+%F %T') skip  $name seed $seed (already running)" >> "$OUT/logs/queue.log"; return 0
  fi
  # POSIX df output in 1 KiB blocks works on both macOS and Linux (df -g is macOS-only)
  free_gb=$(df -Pk "$OUT" | awk 'NR==2 {print int($4 / 1048576)}')
  if [ "$free_gb" -lt "$MIN_FREE_GB" ]; then
    echo "$(date '+%F %T') SKIP  $name seed $seed: only ${free_gb} GB disk free (< $MIN_FREE_GB GB)" >> "$OUT/logs/queue.log"; return 0
  fi
  echo "$(date '+%F %T') start $name seed $seed" >> "$OUT/logs/queue.log"
  # shellcheck disable=SC2086  # overrides is a space-separated list on purpose
  if $PY scripts/train.py --config "$cfg" --seed "$seed" --name "$name" \
       --override paths.results_dir="$OUT" $overrides > "$OUT/logs/${name}_seed${seed}.log" 2>&1; then
    echo "$(date '+%F %T') done  $name seed $seed" >> "$OUT/logs/queue.log"
  else
    echo "$(date '+%F %T') FAIL  $name seed $seed (see logs/${name}_seed${seed}.log)" >> "$OUT/logs/queue.log"
  fi
}
export -f run_one

grep -v '^\s*#' "$JOBS" | grep -v '^\s*$' | tr '\n' '\0' | xargs -0 -n 1 -P "$PARALLEL" bash -c 'run_one "$0"'
$PY scripts/summarize.py --results "$OUT" > /dev/null
echo "$(date '+%F %T') queue finished; tables in $OUT/tables" >> "$OUT/logs/queue.log"
