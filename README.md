# Predicting Sepsis Deterioration Trajectories

**A multi-task temporal and graph-based approach to sepsis early warning.**

Course project for AI651 (LUMS, Fall 2026). We build models that, from the last 24 hours of routinely
recorded ICU data, forecast a patient's vital signs, estimate their current sepsis risk and estimate how
far away onset is, all at once. We then test whether modelling the relationships between clinical variables
with a graph attention network adds anything over a temporal Transformer of the same size. This README
describes the project and ends with the final results.

Team: Syed Muhammad Raza Abbas Jafferi · Taha Razzaq · Syed Obaidullah Hassan Chishti

## The project

At every ICU hour *t*, a single model jointly predicts:

1. **Future vitals:** HR, O2Sat, Temp, SBP, MAP, DBP and Resp at *t+1 … t+6 h* (trajectory forecasting)
2. **Sepsis risk:** probability that sepsis onset occurs within the next 6 h
3. **Time to onset:** which bucket the onset falls in (1–6, 6–12, 12–24, >24 h / never)

**Pre-onset protocol (final results).** No prediction is ever made from data at or after sepsis onset. Each
septic stay is cut at the clinical onset hour, so every window in every split ends before onset, and the
positive risk hours are exactly the 6 h before onset. Earlier runs also scored hours after onset, which are
easy positives and not early warning, so their numbers are not comparable with the final ones.
`scripts/check_leakage.py` verifies the cut: 10,365 hours at or after onset are excluded, no window ends at
or after onset, and replacing every input from onset onwards with random noise leaves the predictions
exactly unchanged. Details: [docs/methodology.md](docs/methodology.md).

**Research question:** does explicitly modelling the relationships between the 33 clinical variables with a
Graph Attention Network (GAT), combined with a temporal Transformer, improve these tasks over a plain
temporal Transformer of the same size? A well-tested negative result is a valid outcome.

**Scope:** early warning only. The models flag rising sepsis risk and forecast vital-sign trajectories; they
make no treatment or drug recommendations. The data contain vitals, labs and labels but almost no
treatment history, so treatment questions are out of scope.

## Data

PhysioNet/CinC Challenge 2019, *Early Prediction of Sepsis from Clinical Data* (open access): 40,336 ICU
patients from two hospitals, 1.55 M hourly rows of vitals, labs and demographics, 7.3% of patients septic
(1.8% of hours positive). `SepsisLabel` turns on 6 h before clinical onset.

- Hospital A is split 70/15/15 by patient into train / validation / test_A (stratified on sepsis).
- **Hospital B is held out entirely** as an external test set (test_B), never used for training or tuning.
- Preprocessing is strictly causal: values are forward-filled only, normalised with training-set
  statistics, and never-observed values become 0 (the training mean). Total length of stay is never a
  feature, because septic records are truncated and it would leak the label.

Every model gets the same inputs for a 24 h lookback window: the 33 normalised variables (7 vitals and 26
labs), a missingness mask, log time since each variable was last measured, a padding flag, and static
features (age, gender, ICU unit, time since hospital admission, hours in ICU so far). Inputs are clipped to the
range seen in the training patients, which guards against data-entry errors at Hospital B. During training each
patient contributes 8 random windows per epoch and septic patients 4× as many. Details: [docs/data.md](docs/data.md).

## Models

| Model | Config | Predicts | Notes |
|---|---|---|---|
| Persistence | `persistence.yaml` | vitals | last observed value |
| Linear regression | `linear.yaml` | vitals | flattened window → vitals |
| MLP multi-task | `mlp.yaml` | all | simplest all-task model |
| GRU-D | `grud.yaml` | all | recurrent, learned missingness decay |
| Informer (encoder) | `informer.yaml` | all | ProbSparse self-attention + distilling |
| Autoformer (encoder) | `autoformer.yaml` | all | series decomposition + auto-correlation |
| Temporal Transformer | `transformer.yaml` | all | **primary baseline**, parameter-matched to the GAT model |
| GAT + Temporal Transformer | `gat_transformer.yaml` | all | **proposed**, learned graph over variables |
| GAT + Temporal Transformer | `gat_clinical_prior.yaml` | all | same model, graph from clinical organ systems |
| GAT + Temporal Transformer | `gat_correlation.yaml` | all | same model, graph from training-set correlations |
| GAT + Temporal Transformer | `gat_none.yaml` | all | same model, no edges (each variable attends only to itself) |
| GAT + Temporal Transformer | `gat_random.yaml` | all | same model, random graph with as many edges as the clinical prior |
| GATv2 + Temporal Transformer | `gatv2.yaml` | all | GATv2 attention, learned graph |

All multi-task models share the same three prediction heads and loss, so differences come from the encoder.
The onset loss is class-weighted (balanced inverse bucket frequencies), because most hours fall in the
">24 h / never" bucket.

**Model selection (since 2026-11-25).** Each head is taken from the epoch with its own best validation
score (risk AUPRC, vitals MAE, onset macro-F1). Training stops when no head has improved for 5 epochs.
Previously one checkpoint was chosen on AUPRC alone, which stopped every head after 1–6 epochs.
`--override train.selection=risk_auprc` restores the old protocol.
Informer and Autoformer use their encoders only (vitals come from the shared forecast head, not their
decoders). Details: [docs/methodology.md](docs/methodology.md).

## Evaluation

| Project brief | Reported as |
|---|---|
| AUROC, AUPRC | hourly sepsis risk on test_A and test_B |
| Calibration | Brier score, ECE, calibration slope and intercept, before and after Platt scaling fitted on validation |
| Early-warning utility | Challenge 2019 normalised utility on the pre-onset stays; detection rate; utility at 1 false-alarm hour per patient-day |
| Trajectory MAE | vitals forecast MAE over 7 vitals × 6 hours, clinical units, measured values only |
| (time to alert) | onset-bucket macro-F1 |

Alarm thresholds and the Platt recalibration are fitted on the Hospital A validation set and then frozen.
Onset is also reported per bucket, as balanced accuracy, and on septic patients only. Models run with 3 seeds
are compared with a paired, patient-level bootstrap over the test patients and all seeds
(`scripts/bootstrap_compare.py`). Details: [docs/evaluation.md](docs/evaluation.md).

## Repository layout

```
sepsis-trajectory/
├── configs/
│   ├── default.yaml           shared settings (data, model, training, evaluation)
│   └── experiments/           one file per model (inherits default.yaml)
├── data/                      raw/ and processed/ (not committed)
├── docs/                      data, methodology, evaluation, experiment plan
├── scripts/
│   ├── download_data.sh       fetch the Challenge 2019 data (Kaggle) and the official scorer
│   ├── preprocess.py          raw → processed (causal, train-only normalisation)
│   ├── train.py               train and evaluate one model / seed
│   ├── jobs/                  job lists for run_queue.sh (pre_onset.txt = final runs)
│   ├── run_queue.sh           run a job list, N jobs in parallel, skipping finished runs
│   ├── supervise.sh           restart run_queue.sh if it stops
│   ├── run_analysis.sh        tables, bootstrap, attention, calibration and leakage check
│   ├── summarize.py           results tables
│   ├── bootstrap_compare.py   paired multi-seed bootstrap between models
│   ├── calibration_report.py  calibration tables and reliability plot
│   ├── attention_analysis.py  GAT attention maps and graph-branch ablation
│   ├── check_leakage.py       pre-onset leakage checks
│   └── run_mid_eval.sh        mid-project run (all models, seed 0)
├── src/sepsis/                data, graphs, models, training, evaluation
└── results/
    ├── pre_onset/             final results (see below)
    ├── per_task/              earlier per-task-selection run (old protocol)
    └── RESULTS.md             mid-project evaluation (old protocol)
```

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
SOURCE=physionet bash scripts/download_data.sh   # straight from PhysioNet, no account needed
# or: bash scripts/download_data.sh              # Kaggle mirror, needs a Kaggle API token (docs/data.md)
python scripts/preprocess.py      # once; writes data/processed/ (~1 min, ~2 GB RAM)
PY=.venv/bin/python bash scripts/run_queue.sh      # final runs: scripts/jobs/pre_onset.txt -> results/pre_onset/
PY=.venv/bin/python bash scripts/run_analysis.sh   # tables, bootstrap, attention, calibration, leakage check
```

Hardware: the device is picked automatically (CUDA, then Apple-silicon MPS, then CPU). An M2 MacBook with
16 GB runs one model in 1–31 min. The final job list has 41 runs, all run on an M2 MacBook (MPS). By
default `run_queue.sh` runs 2 jobs at a time and does not start a run when less than `MIN_FREE_GB` (default 2) of disk is free.

One model on its own: `python scripts/train.py --config configs/experiments/gat_transformer.yaml --seed 0`.
Each run writes `config.yaml`, `run_info.json`, `history.json`, `thresholds.json` and `metrics.json` to
`results/pre_onset/<model>/seed<k>/`, plus one weight snapshot per head (`best_<task>.pt`, not committed).
`run_queue.sh` skips runs that are already done. `--eval-only` re-evaluates a finished run from its
saved snapshots without retraining.

## Final results (pre-onset protocol, 2026-12-15)

All tables are in [results/pre_onset/tables/](results/pre_onset/tables/). Each model was run on an Apple M2
MacBook (MPS). The Transformer and the GAT variants have 3 seeds each (mean ± std). The baselines and the
single-factor ablations have seed 0 only. Because hours after onset are no longer scored, the task is harder
than in the earlier runs, and the hourly prevalence of positive risk hours is only 1.4% at Hospital A and 0.9%
at Hospital B.

### Hospital A test set (test_A)

| Model | Seeds | AUROC | AUPRC | Utility | Utility@1FA | Onset macro-F1 | Vitals MAE |
|---|--:|--:|--:|--:|--:|--:|--:|
| Persistence | 1 | – | – | – | – | – | 6.437 |
| Linear | 1 | – | – | – | – | – | 5.993 |
| MLP | 1 | 0.736 | 0.034 | 0.133 | 0.104 | 0.252 | 6.408 |
| GRU-D | 1 | 0.740 | 0.032 | 0.126 | -0.006 | 0.248 | **5.786** |
| Informer | 1 | 0.736 | 0.039 | 0.165 | 0.160 | 0.275 | 5.999 |
| Autoformer | 1 | 0.744 | 0.031 | 0.105 | -0.009 | 0.237 | 5.972 |
| Transformer | 3 | **0.759 ± 0.005** | 0.038 ± 0.000 | 0.168 ± 0.018 | 0.101 ± 0.034 | **0.279 ± 0.002** | 5.924 ± 0.013 |
| GAT + Transformer (learned) | 3 | 0.751 ± 0.013 | 0.039 ± 0.003 | 0.166 ± 0.004 | 0.120 ± 0.031 | 0.270 ± 0.008 | 5.931 ± 0.027 |
| GAT + Transformer (clinical prior) | 3 | 0.743 ± 0.008 | 0.037 ± 0.001 | 0.171 ± 0.004 | 0.112 ± 0.020 | 0.271 ± 0.006 | 5.944 ± 0.013 |
| GAT + Transformer (correlation) | 3 | 0.742 ± 0.002 | 0.038 ± 0.001 | 0.164 ± 0.013 | 0.144 ± 0.006 | 0.275 ± 0.002 | 5.912 ± 0.009 |
| GAT + Transformer (no edges) | 3 | 0.754 ± 0.008 | 0.041 ± 0.002 | 0.177 ± 0.014 | 0.155 ± 0.004 | 0.274 ± 0.004 | 5.926 ± 0.043 |
| GAT + Transformer (random graph) | 3 | 0.740 ± 0.011 | **0.042 ± 0.002** | **0.178 ± 0.010** | **0.156 ± 0.009** | 0.273 ± 0.006 | 5.936 ± 0.002 |
| GATv2 + Transformer (learned) | 3 | 0.749 ± 0.006 | 0.039 ± 0.001 | 0.164 ± 0.009 | 0.153 ± 0.005 | 0.277 ± 0.004 | 5.934 ± 0.011 |

### Hospital B, external test set (test_B)

| Model | Seeds | AUROC | AUPRC | Utility | Utility@1FA | Onset macro-F1 | Vitals MAE |
|---|--:|--:|--:|--:|--:|--:|--:|
| Persistence | 1 | – | – | – | – | – | 6.961 |
| Linear | 1 | – | – | – | – | – | 6.625 |
| MLP | 1 | 0.665 | 0.018 | -0.032 | -0.012 | 0.247 | 7.142 |
| GRU-D | 1 | 0.718 | 0.021 | -0.025 | -0.033 | 0.243 | **6.468** |
| Informer | 1 | 0.679 | 0.022 | 0.012 | 0.043 | 0.256 | 6.701 |
| Autoformer | 1 | **0.740** | 0.022 | -0.011 | -0.048 | 0.243 | 6.729 |
| Transformer | 3 | 0.721 ± 0.007 | 0.023 ± 0.000 | 0.024 ± 0.041 | 0.031 ± 0.014 | **0.266 ± 0.002** | 6.629 ± 0.026 |
| GAT + Transformer (learned) | 3 | 0.707 ± 0.008 | 0.024 ± 0.001 | 0.028 ± 0.019 | 0.030 ± 0.022 | 0.258 ± 0.007 | 6.719 ± 0.049 |
| GAT + Transformer (clinical prior) | 3 | 0.706 ± 0.003 | 0.022 ± 0.001 | 0.010 ± 0.055 | 0.015 ± 0.026 | 0.254 ± 0.004 | 6.687 ± 0.016 |
| GAT + Transformer (correlation) | 3 | 0.702 ± 0.009 | 0.024 ± 0.000 | 0.013 ± 0.040 | 0.055 ± 0.006 | 0.256 ± 0.001 | 6.652 ± 0.038 |
| GAT + Transformer (no edges) | 3 | 0.720 ± 0.009 | **0.025 ± 0.001** | **0.066 ± 0.021** | **0.076 ± 0.014** | 0.259 ± 0.001 | 6.637 ± 0.058 |
| GAT + Transformer (random graph) | 3 | 0.693 ± 0.011 | 0.023 ± 0.002 | 0.035 ± 0.027 | 0.046 ± 0.020 | 0.255 ± 0.002 | 6.695 ± 0.013 |
| GATv2 + Transformer (learned) | 3 | 0.701 ± 0.011 | 0.024 ± 0.001 | 0.050 ± 0.028 | 0.073 ± 0.025 | 0.260 ± 0.002 | 6.704 ± 0.028 |

Utility = Challenge utility on the pre-onset stays at the validation-chosen best threshold; Utility@1FA =
utility at a threshold allowing 1 false-alarm hour per non-septic patient-day; Vitals MAE in clinical units.
Calibration, Brier score, detection rates, warning times and per-vital errors are in the full tables.

### Does the graph help? (paired bootstrap, 3 seeds)

Full table: [results/pre_onset/tables/comparisons.md](results/pre_onset/tables/comparisons.md). Each GAT
variant is compared with the parameter-matched Transformer, and with the GAT that has no edges.

- **No graph beats the Transformer on ranking.** On Hospital A, the learned graph and GATv2 do not differ
  significantly from the Transformer on AUROC, AUPRC or utility (GATv2 has a 0.01 worse vitals MAE). The fixed graphs (clinical
  prior, correlation) have a lower AUROC (by 0.015–0.016, p < 0.01). On Hospital B, every graph variant has
  a lower AUROC than the Transformer (by 0.015–0.029, p < 0.001), and the vitals forecasts are slightly
  worse too.
- **The graph structure itself adds nothing.** On risk, the GAT with no edges matches or beats every graph
  variant. Against it, the clinical-prior and correlation graphs have a lower AUROC and AUPRC on both hospitals. The
  clinical-prior graph is also not better than a random graph with the same number of edges: its AUPRC is
  lower on both hospitals, and its AUROC is the same on Hospital A and 0.013 higher on Hospital B.
- **What does differ is calibration-in-the-large.** Every GAT variant has a lower Brier score than the
  Transformer (p < 0.001), because its raw risk is less inflated. After recalibration (below) this gap
  disappears.
- **Answer to the research question:** on this data, modelling the relationships between clinical variables
  with a graph attention network does not improve early warning, onset timing or vital-sign forecasting over
  a temporal Transformer of the same size. This is a well-tested negative result: 3 seeds, a paired
  bootstrap, two hospitals, and controls with no edges and with a random graph.

### What the GAT attends to

Attention analysis on 4,000 pre-onset and 4,000 non-septic windows per run:
[results/pre_onset/attention/](results/pre_onset/attention/).

- The learned graph does not rediscover clinical structure. Its attention mass on clinical-prior edges
  (0.17–0.18) is slightly below what uniform attention would give (0.186).
- Attention mostly follows how often a variable is measured. In the learned graph, the attention a variable
  receives has a Spearman correlation of about 0.8 with its observed rate.
- On Hospital A, replacing the graph-branch output with its mean barely changes risk AUROC (at most
  ±0.007), but raises
  vitals MAE. The GAT with no edges shows the same rise, so that branch helps as an extra per-variable
  encoder, not because of the graph.

### Ablations (seed 0, Hospital A)

| Change | Transformer AUROC | GAT (learned) AUROC | Transformer vitals MAE | GAT vitals MAE |
|---|--:|--:|--:|--:|
| Full model, 3-seed mean | 0.759 | 0.751 | 5.924 | 5.931 |
| No time-since-measured input | 0.734 | 0.720 | 5.936 | 5.929 |
| No missingness mask | 0.749 | 0.730 | 5.939 | 5.908 |
| No static features | 0.759 | 0.749 | 5.893 | 5.925 |
| Lookback 12 h | 0.733 | 0.764 | 5.952 | 5.904 |
| Lookback 48 h | 0.736 | 0.757 | 5.935 | 5.912 |
| Risk task only | 0.731 | 0.749 | – | – |
| Vitals task only | – | – | **5.639** | **5.635** |

- **Time since last measurement matters most.** Removing it costs 0.025–0.031 AUROC. Measurement timing
  carries real signal about how worried the care team is.
- **Static features matter for alarms, not ranking.** Without them, AUROC barely moves, but utility at the
  best threshold falls (Transformer 0.168 → 0.106, GAT 0.166 → 0.128). The GAT also raises 3.3
  false-alarm hours per patient-day at that threshold, against 1.7 with static features.
- **Lookback length** changes AUROC by up to 0.03 in either direction with one seed, which is within seed
  noise. 24 h is a reasonable default.
- **Multi-task learning helps risk and costs vitals.** A risk-only model loses AUROC (0.731 vs 0.759 for
  the Transformer) and most of its utility at one false alarm per day. A vitals-only model forecasts better
  (5.64 vs 5.92), the best vitals MAE of any model.

### Calibration

Full report: [results/pre_onset/calibration/calibration.md](results/pre_onset/calibration/calibration.md).

- Raw risk scores are badly over-confident. For the Transformer and GAT models, the mean predicted risk is
  0.06–0.08 while the true rate is 0.014 (Hospital A) and 0.009 (Hospital B), and the calibration slope is
  about 0.15. This mostly reflects the 4× oversampling of septic patients during training.
- Platt scaling fitted on Hospital A validation fixes this on Hospital A (ECE 0.0005–0.0007, slope
  0.88–0.94). On Hospital B the recalibrated ECE is 0.004–0.005 with a slope of about 0.8, so calibration
  only partly transfers to a new hospital.

### Summary

- Early warning before onset is hard on this data. The best Hospital A AUROC is about 0.76 and the best
  AUPRC is 0.042, against a base rate of 0.014.
- Generalisation to a new hospital is the main gap. AUROC drops to 0.67–0.74 at Hospital B, and the
  utility of every model is close to zero there.
- For risk, the plain Transformer is as good as any graph model. For vital-sign forecasting, GRU-D and a
  vitals-only Transformer are best.
- No model separates the onset buckets well (macro-F1 at most 0.28).
- The models are for early warning only. They flag rising sepsis risk and forecast vital-sign trajectories,
  and make no treatment recommendations.

## Earlier results (old protocol, not comparable)

These runs also scored hours after sepsis onset, so their risk numbers are higher and not comparable with
the final results above. They are kept for reference.

- Mid-project evaluation, 2026-11-24, seed 0, one checkpoint chosen on validation AUPRC:
  [results/RESULTS.md](results/RESULTS.md).
- All models with per-task selection, weighted onset loss and input clipping, 2026-11-25 onwards:
  [results/per_task/RESULTS.md](results/per_task/RESULTS.md).
