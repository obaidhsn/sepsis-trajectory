#!/usr/bin/env bash
# Unattended overnight run: wait for any training already running, run the queue, then the analysis.
# Keeps the Mac awake for the whole time (caffeinate; system sleep is only prevented on AC power).
#   nohup bash scripts/supervise.sh &
set -uo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-results/pre_onset}
LOG="$OUT/logs/queue.log"
caffeinate -dimsu -w $$ &
while pgrep -f "scripts/train.py" > /dev/null; do sleep 60; done   # runs started by an earlier queue
PARALLEL=${PARALLEL:-2} bash scripts/run_queue.sh
echo "$(date '+%F %T') analysis start" >> "$LOG"
if bash scripts/run_analysis.sh > "$OUT/logs/analysis.log" 2>&1; then status=OK; else status="FAILED (see logs/analysis.log)"; fi
fails=$(grep -cE "FAIL|SKIP " "$LOG" || true)
echo "$(date '+%F %T') ALL FINISHED: analysis $status; $fails failed/skipped runs; $(df -h "$OUT" | awk 'NR==2 {print $4}') disk free" | tee -a "$LOG" > "$OUT/logs/FINISHED.txt"
osascript -e "display notification \"Analysis $status, $fails failed/skipped runs\" with title \"sepsis-trajectory queue finished\" sound name \"Glass\"" 2>/dev/null || true
