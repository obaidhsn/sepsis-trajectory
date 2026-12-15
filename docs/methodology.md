# Methodology

## Inputs

Every model receives the same per-hour features for the window [t−L+1, t]:
normalised values `x`, mask `m`, log time-since-measured `d`, and a padding flag
(3·33 + 1 = 100 features per hour), plus the static vector `s` at hour *t*.
Default lookback L = 24 h, horizon H = 6 h.

## Outputs (`src/sepsis/models/heads.py`)

| Key | Shape | Task |
|---|---|---|
| `vitals` | B×H×7 | normalised vitals at t+1…t+6 |
| `risk` | B | logit of onset within 6 h at hour *t* < t_sepsis |
| `onset` | B×4 | logits over onset buckets |

## Models (`src/sepsis/models/`)

- **Persistence** (`baselines.py`): repeat the last forward-filled value.
- **Linear** (`baselines.py`): one linear layer from the flattened window to future vitals.
- **MLP** (`baselines.py`): flattened window + static → 2 hidden layers → three heads.
- **GRU-D** (`grud.py`): GRU with learned decay of inputs toward the mean and of the hidden state,
  driven by time since last measurement (Che et al., 2018).
- **Temporal Transformer** (`transformer.py`): linear input projection + learned positional embedding
  → causal Transformer encoder (pre-norm) → last-hour representation, fused with static features.
  **Primary baseline.**
- **GAT + Temporal Transformer** (`gat_transformer.py`): the same temporal encoder, plus a GAT branch.
  Each of the 33 variables is a node whose features are its own window of (value, mask, delta),
  projected and summed with a learned node-identity embedding. Two dense multi-head GAT layers
  (`gat.py`) with residuals, then mean-pooling over nodes. Temporal, graph and static
  representations are concatenated into a shared patient state that feeds the heads. **Proposed model.**

The GAT is implemented densely in plain PyTorch rather than with PyTorch Geometric. With 33 nodes this is
as fast, avoids a heavy dependency, and makes attention matrices easy to extract
(`GATTransformer.attention_maps()`). This is a change from the proposal's wording and should be mentioned in the report.

### Fair comparison

The Transformer baseline differs from the proposed model **only** by the GAT branch:
same inputs, heads, splits, loss and training. Its `hidden_dim` is set so the parameter counts match.
Run `python scripts/count_params.py` after any architecture change. At the moment that gives 165,575 for
the Transformer (hidden 72) vs. 159,855 for the GAT model (hidden 64).

## Graphs (`src/sepsis/graphs/builders.py`)

| `model.graph` | Edges |
|---|---|
| `learned` | fully connected; attention learns weights |
| `clinical_prior` | variables in the same organ system (`constants.ORGAN_GROUPS`) |
| `correlation` | \|Pearson r\| ≥ 0.2 on co-observed training values |
| `none` | self-loops only (graph branch without neighbours) |

The organ-system grouping is a first draft. Review it as a team and cite a source in the report.

## Loss (`src/sepsis/training/losses.py`)

L = λ_v·L_vitals + λ_r·L_risk + λ_t·L_time

- L_vitals: MAE over future values that were actually measured
- L_risk: BCE with `risk_pos_weight` (default 10)
- L_time: cross-entropy over onset buckets, **class-weighted** (`onset_class_weights: auto`). The weights are
  the balanced inverse frequencies n / (K·n_k) of the buckets in the training windows, computed at the start
  of each run and saved in `config.yaml` and `run_info.json`. Without them over 90% of windows sit in the
  ">24 h / never" bucket and the head learned to predict only that bucket (macro-F1 ≈ 0.25, the
  mid-evaluation runs).

The λ's and the positive weight are tuned on validation.

## Training (`src/sepsis/training/trainer.py`)

AdamW and gradient clipping. **Per-task model selection** (`train.selection: per_task`, the default):

- After every epoch the validation set is scored on each task: risk AUPRC, vitals MAE, onset macro-F1.
- A weight snapshot is kept at each task's best epoch (`best_risk.pt`, `best_vitals.pt`, `best_onset.pt`).
  At test time each head's output comes from its own snapshot (`training.trainer.PerTaskSelection`);
  thresholds are still chosen on validation with the risk snapshot.
- Training stops when **no** task has improved by more than `train.min_delta` (0.001) for `train.patience`
  (5) epochs, up to `train.epochs` (30).

Why: in the mid-evaluation runs validation AUPRC peaked in epoch 1–6 and then fluctuated between about
0.05 and 0.07 from epoch to epoch while the training loss kept falling. Stopping and choosing one
checkpoint on AUPRC alone therefore also froze the vitals and onset heads at an early, noisy epoch.
The original protocol is still available as `--override train.selection=risk_auprc`.

## Prediction targets and leakage control (pre-onset protocol, `data.pre_onset_only: true`)

**No prediction is made from data at or after sepsis onset.** For every septic patient the stay is cut at the
clinical onset hour t_sepsis (= first `SepsisLabel` hour + 6, the Challenge definition). Every window used for
training, model selection, threshold selection, calibration and testing, in every split and for every task,
ends at an hour t < t_sepsis. Non-septic stays are used in full.

| Task | Definition at hour t (only hours t < t_sepsis of septic patients, all hours of others) |
|---|---|
| Risk | P(onset within the next 6 h), i.e. t_sepsis − 6 ≤ t < t_sepsis. Positive hours are exactly the 6 h before onset |
| Time to onset | hours left t_sepsis − t in buckets 1–6, 6–12, 12–24, >24 h or never septic |
| Vitals | HR, O2Sat, Temp, SBP, MAP, DBP, Resp at t+1…t+6. Only the forecast *targets* may lie after onset; the inputs never do |

- Why: `SepsisLabel` stays 1 after onset, so 37% of positive hours in every split (4,487 of 12,005 in train;
  3,969 of 10,780 at Hospital B) came from patients who were already septic. Those hours are easy positives and
  are not early warning. The earlier protocol (`results/per_task/`) included them, and also put hours at or after
  onset into the ≤6 h onset bucket. Results from the two protocols are not comparable.
- Inputs are causal: forward-fill only uses earlier values, time-since-measured only looks back, and a
  window holds hours [t−L+1, t].
- `scripts/check_leakage.py` checks this on every split (no window ends at or after onset; positives are
  exactly the 6 h before onset) and replaces all inputs at hours ≥ t_sepsis of 150 septic test patients with
  random noise. The predictions of the Transformer and the GAT + Transformer do not change at all (max
  |Δ| = 0.0). Output: `results/pre_onset/leakage_check.json`.
- Septic patients with no hour before onset (onset at hour 0, so nothing is left after the cut) are removed
  from every split, since they have no hour to predict from. With the Challenge definition, onset is at the
  earliest hour 6, so no patient is removed in this dataset (0 in every split, recorded in each run's
  `run_info.json`). The filter guards against other onset definitions or data versions.
- One function, `sepsis.data.prepare.prepare_data`, applies each run's data preparation: input clipping,
  input ablations, the pre-onset cut and this filter. Training and every script that reloads a trained run
  (attention analysis, leakage check) use it, rebuilding the preparation from the run's saved config.
- Statistics fitted on the training patients (normaliser, input clipping range, correlation graph) use
  their whole stays. This is training data only and does not touch validation or test patients.
- Early-warning metrics are computed on the same cut stays (see `evaluation.md`), so the utility score is a
  pre-onset utility, not the official Challenge number.

Per-task selection uses up to three snapshots of the same architecture, so it is a selection rule, not a
larger model. The parameter count reported is that of one model.

## Ablations

1. Graph type: learned / clinical prior / correlation / none / random (same edge count as clinical prior); GATv2 attention
2. Inputs: without mask / delta / static features (`data.use_mask|use_delta|use_static=false`)
3. Single-task vs. multi-task: `--override "train.tasks=[risk]"`
4. Lookback: `--override data.lookback=12|24|48`

## Decisions

- **Hours after onset** (resolved 2026-12-10): excluded from every task, split and stage; see "Prediction
  targets and leakage control" above.
- **Input ablations**: `data.use_mask`, `data.use_delta`, `data.use_static` = false zero that input block
  (shapes and parameter counts unchanged).
