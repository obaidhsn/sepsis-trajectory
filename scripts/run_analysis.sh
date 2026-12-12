#!/usr/bin/env bash
# After scripts/run_queue.sh: tables, paired bootstrap (multi-seed) and GAT attention analysis.
#   bash scripts/run_analysis.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
OUT=${OUT:-results/pre_onset}
$PY scripts/summarize.py --results "$OUT"
$PY scripts/bootstrap_compare.py --results "$OUT" --reference transformer
for split in test_A test_B; do
  $PY scripts/attention_analysis.py --results "$OUT" --split "$split"
done
$PY scripts/calibration_report.py --results "$OUT"
$PY scripts/check_leakage.py
