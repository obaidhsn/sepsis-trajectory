"""Per-run data preparation, shared by training and every script that reloads a trained run.

`prepare_data(cfg)` turns the preprocessed patients into exactly what a run with config `cfg` was
trained and evaluated on. scripts/train.py, scripts/attention_analysis.py and scripts/check_leakage.py
all call it, so an analysis of a saved run sees the same inputs the run itself saw.

Steps, in order (each controlled by cfg["data"]):
1. clip_inputs (default true): clip every normalised input to the range seen in the training patients.
   Training data is unchanged; val/test outliers (e.g. data-entry errors at Hospital B) are clipped.
2. use_mask / use_delta / use_static (default true): input ablations. A disabled block is zeroed for
   every patient; shapes and parameter counts are unchanged, targets are unaffected.
3. pre_onset_only (default false): septic stays are cut at onset (t_end = t_sepsis), so every window
   ends at an hour t < t_sepsis.
4. Patients with no hour left to predict from (t_end == 0, i.e. onset at hour 0) are removed from
   every split. They contribute no windows, and the training sampler cannot draw an hour from an
   empty stay. The number removed per split is recorded in the returned info.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .dataset import apply_pre_onset_cut, n_hours
from .preprocess import load_processed


def data_key(cfg: dict) -> tuple:
    """Everything in the config that changes the prepared data (runs with equal keys share it)."""
    d = cfg["data"]
    return (str(Path(cfg["paths"]["processed_dir"])), bool(d.get("clip_inputs", True)),
            bool(d.get("use_mask", True)), bool(d.get("use_delta", True)), bool(d.get("use_static", True)),
            bool(d.get("pre_onset_only", False)))


def drop_patients_without_hours(patients: dict, splits: dict) -> tuple[dict, dict]:
    """Remove patients with no hour to predict from (n_hours == 0, e.g. onset at hour 0 after the
    pre-onset cut) from every split. splits.json also stores non-list entries (the split seed); only
    patient lists are filtered. Returns (new splits, number removed per split)."""
    removed = {s: sum(n_hours(patients[p]) == 0 for p in ids) for s, ids in splits.items() if isinstance(ids, list)}
    kept = {s: [p for p in ids if n_hours(patients[p]) > 0] if isinstance(ids, list) else ids
            for s, ids in splits.items()}
    return kept, removed


def prepare_data(cfg: dict, verbose: bool = True) -> tuple[dict, dict, dict]:
    """Load data/processed and apply the run's preparation. Returns (patients, splits, info)."""
    patients, splits = load_processed(cfg["paths"]["processed_dir"])
    d = cfg["data"]
    info: dict = {}
    log = print if verbose else (lambda *_: None)

    if d.get("clip_inputs", True):
        lo = np.min([patients[p]["x"].min(0) for p in splits["train"]], axis=0)
        hi = np.max([patients[p]["x"].max(0) for p in splits["train"]], axis=0)
        n_clipped = 0
        for rec in patients.values():
            n_clipped += int(((rec["x"] < lo) | (rec["x"] > hi)).sum())
            np.clip(rec["x"], lo, hi, out=rec["x"])
        info["inputs_clipped_to_train_range"] = n_clipped
        log(f"clipped {n_clipped:,} input values outside the training range")

    ablated = [k for k, flag in (("mask", "use_mask"), ("delta_n", "use_delta"), ("s", "use_static"))
               if not d.get(flag, True)]
    if ablated:
        for rec in patients.values():
            for k in ablated:
                rec[k] = np.zeros_like(rec[k])
        info["ablated_inputs"] = ablated
        log(f"input ablation: zeroed {ablated}")

    if d.get("pre_onset_only", False):
        # Every window (train, val, test; every task) ends at an hour t < t_sepsis. Risk at hour t is
        # then "onset within the next 6 h"; time-to-onset is 1-6 / 6-12 / 12-24 / >24 h or never.
        dropped = apply_pre_onset_cut(patients)
        info["pre_onset_only"] = True
        info["hours_at_or_after_onset_excluded"] = int(dropped)
        log(f"pre-onset protocol: excluded {dropped:,} hours at/after onset (all splits)")

    splits, removed = drop_patients_without_hours(patients, splits)
    if any(removed.values()):
        log("removed patients with no hours before onset: " + ", ".join(f"{s} {n}" for s, n in removed.items() if n))
    info["patients_without_prediction_hours_removed"] = removed
    return patients, splits, info
