# Experiments

## Priority order

Time is short, so run the experiments in this order and stop wherever the deadline hits:

1. **Core result:** `transformer` vs `gat_transformer`, 3 seeds, test_A and test_B
2. **Baselines:** persistence, linear, MLP, GRU-D
3. **Graph ablation:** `gat_clinical_prior`, `gat_correlation`, `gat_none`
4. **Multi-task vs single-task**
5. **Lookback:** 12 / 24 / 48 h
6. **Mask/delta input ablation**
7. Autoformer / Informer forecasting baselines (only if time permits)

## Commands

```bash
bash scripts/run_all.sh                       # steps 1–3
SEEDS="0" bash scripts/run_all.sh             # one seed, for the mid-project update
python scripts/summarize.py --split test_A
python scripts/compare.py results/gat_transformer/seed0 results/transformer/seed0
```

## Pre-onset protocol queue (2026-12-10, current, `results/pre_onset/`)

Course-staff requests: no post-onset data in any prediction (risk and time-to-onset defined on pre-onset
windows only, see methodology.md), temporal vs graph models over several seeds, calibration on the held-out
hospital as well as accuracy.

```bash
bash scripts/supervise.sh        # 41 runs in scripts/jobs/pre_onset.txt, 2 at a time, then run_analysis.sh
python scripts/check_leakage.py  # structural + noise-perturbation leakage check
```

Order: transformer + 4 GAT graphs × 3 seeds → baselines → random graph / GATv2 × 3 seeds → ablations (seed 0).

## Queue (2026-12-10, per-task protocol, `results/per_task/`), superseded

```bash
bash scripts/run_queue.sh        # jobs in scripts/jobs/next.txt, 2 at a time, resumable; progress in results/per_task/logs/queue.log
bash scripts/run_analysis.sh     # summary tables, paired bootstrap vs transformer, GAT attention analysis (test_A + test_B)
```

- Seeds 1–2 for transformer and the three GAT graphs; seeds 0–2 for `gat_none`.
- Single-task (risk only / vitals only), lookback 12 / 48 h, and input ablations (`data.use_mask`, `data.use_delta`,
  `data.use_static` = false zero that input block) for transformer and gat_transformer, seed 0.
- `scripts/attention_analysis.py`: mean GAT attention (pre-onset vs non-septic), row entropy, alignment with the
  clinical prior, correlation with observation rate, graph-branch mean-ablation, seed stability.

## Results log

Add a row for every run you want to keep. Paste numbers from `results/<name>/seed<k>/metrics.json`.

| Date | Who | Experiment | Seeds | Test A AUPRC | Test A utility | Test B AUPRC | Vitals MAE | Notes |
|---|---|---|---|---|---|---|---|---|
| 2026-11-18 | Obaidullah | persistence | – | – | – | – | 6.437 (A) / 6.961 (B) | no training |
| 2026-11-18 | Obaidullah | linear | 0,1,2 | – | – | – | 5.961 / 6.736 | |
| 2026-11-18 | Obaidullah | mlp | 0,1,2 | 0.058 | 0.317 | 0.033 | 6.389 / 7.161 | |
| 2026-11-18 | Obaidullah | grud | 0,1,2 | 0.055 | 0.284 | 0.040 | 5.819 / 6.518 | best forecaster |
| 2026-11-18 | Obaidullah | transformer | 0,1,2 | 0.063 | 0.310 | 0.044 | 6.135 / 6.890 | primary baseline |
| 2026-11-18 | Obaidullah | gat_transformer | 0,1,2 | 0.058 | 0.333 | 0.040 | 6.244 / 7.174 | learned graph |
| 2026-11-18 | Obaidullah | gat_clinical_prior | 0,1,2 | 0.062 | 0.324 | 0.046 | 6.306 / 7.146 | |
| 2026-11-18 | Obaidullah | gat_correlation | 0,1,2 | 0.062 | 0.335 | 0.045 | 6.220 / 7.027 | |
| 2026-11-18 | Obaidullah | gat_none | 0,1,2 | 0.063 | 0.323 | 0.046 | 6.188 / 6.924 | |
| 2026-11-18 | Obaidullah | transformer_reg, gat_transformer_reg | 0 | 0.050 / 0.054 | 0.304 / 0.349 | 0.038 / 0.046 | 6.42 / 6.48 (A) | lr 3e-4, dropout 0.3, wd 0.01, patience 8: no gain |
| 2026-11-18 | Obaidullah | transformer_nostatic | 0 | 0.059 | 0.271 | 0.035 | 5.94 (A) | `data.use_static=false` |

Means over seeds. Full tables, std and bootstrap CIs: [results.md](results.md).
