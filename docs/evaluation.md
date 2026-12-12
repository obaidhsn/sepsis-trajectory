# Evaluation

All metrics are in `src/sepsis/evaluation/`. They are computed per split (val, test_A, test_B) by `scripts/train.py`.

## Vital forecasting (`metrics.vitals_metrics`)

- MAE and RMSE over **measured** future values only, in clinical units (de-normalised with train std)
- per vital and per forecast hour (trajectory error across the horizon)
- separately for the 12 h before onset in septic patients (`vitals_pre_onset`)

## Sepsis risk (`metrics.risk_metrics`)

Under the pre-onset protocol, every metric is computed only on hours before onset (septic patients) and on all hours
of non-septic patients; risk is "onset within 6 h". Positive hours: 1.4% at Hospital A (test_A), 0.9% at Hospital B.

- AUROC, **AUPRC (main metric)**
- **Calibration** (reported for Hospital A test and the held-out Hospital B):
  Brier score, expected calibration error (15 bins), calibration slope and intercept (logistic regression of
  the outcome on logit(p); perfect = 1 and 0), mean predicted risk vs prevalence, and reliability curves
  (equal-count deciles). The risk loss up-weights positives ×10, so raw probabilities over-estimate risk by
  design. We therefore also report calibration after **Platt scaling fitted on Hospital A validation only**
  and applied unchanged to test_A and test_B (`risk_recalibrated` in `metrics.json`). This is monotone, so
  AUROC, AUPRC and alarm rankings do not change. Hospital B data are never used for recalibration.
  `scripts/calibration_report.py` → `results/pre_onset/calibration/{calibration.md,reliability.png}`.

## Time to onset (`metrics.onset_metrics`)

- macro-F1, per-bucket F1, balanced accuracy and accuracy over buckets, on every hour (`onset`)
- the same restricted to hours of patients who become septic (`onset_septic`). Across all hours more than
  95% are ">24 h / never", so accuracy is meaningless there and macro-F1 is dominated by false positives
  from non-septic patients. The septic-only numbers show whether the head orders onset time correctly.
- absolute error in hours for septic hours, using bucket midpoints (3, 9, 18, 36 h) as the expected value

## Early warning (`early_warning.py`, `utility.py`)

Under the pre-onset protocol, septic stays end at onset, so these are computed on the cut stays: alarms can only be
raised before onset, and the utility omits the Challenge's penalty for hours after onset with no alarm.
It is reported as **pre-onset utility** and is not comparable with Challenge leaderboard scores.

- **Challenge 2019 normalised utility score**: re-implemented in `utility.py`. It was checked against the
  official `evaluate_sepsis_score.py` (6,000 real label sequences, eight kinds of alarm sequences, max
  |difference| 1.5e-14) with `scripts/verify_utility.py`, which was removed in the mid-evaluation commit
  (9cc0b62) and is still in the git history.
- **Detection rate and warning hours**: computed on septic patients with ≥6 h of history before the first
  positive label (2,199 patients per the proposal's profiling). Warning time is `t_sepsis − first alarm`,
  for alarms at or before onset.
- **False alarms per patient-day**: alarm hours and alarm episodes (rising edges) in non-septic patients.

## Threshold protocol

Two thresholds are chosen on **validation** and then frozen:

- `max_utility`: maximises the utility score over a grid
- `fixed_fa`: the lowest threshold with ≤ `eval.fixed_false_alarm_rate` alarm-hours per non-septic patient-day

## Statistical comparison

`scripts/bootstrap_compare.py` runs a paired, patient-level bootstrap (1,000 resamples) of
metric(A) − metric(B) over all seeds the two runs share (each model's metric is its mean over seeds) and
reports a 95% CI and a two-sided bootstrap p-value, for AUPRC, AUROC, Brier, utility (each model at its own
validation threshold) and vitals MAE, on test_A and test_B. Output: `results/pre_onset/tables/comparisons.{md,csv,json}`. Report every comparison against the plain
Transformer this way.
Across seeds, `scripts/summarize.py` reports mean ± std.

## Generalisation

Report the change in each metric from test_A to test_B (Hospital B is never seen during training or tuning).
