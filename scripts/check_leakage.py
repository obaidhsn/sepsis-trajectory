"""Check that no information from sepsis onset onwards reaches any prediction (pre-onset protocol).

1. Structural: with the cut applied, every training and evaluation window of every split ends at an
   hour t < t_sepsis; risk positives are exactly the 6 h before onset; no onset target has <= 0 h left;
   septic patients with onset at hour 0 (no pre-onset hours) are removed and cannot crash the sampler.
2. Empirical: overwrite every input at hours >= t_sepsis of septic test patients with random noise
   and check that the predictions of a (randomly initialised) Transformer and GAT + Transformer do
   not change at all.

    python scripts/check_leakage.py            # writes results/pre_onset/leakage_check.json
"""
import copy
from pathlib import Path

import _bootstrap_path  # noqa: F401
import numpy as np
import torch

from sepsis.config import load_config
from sepsis.data.dataset import PatientSequenceDataset, SepsisWindowDataset, apply_pre_onset_cut, n_hours
from sepsis.data.prepare import drop_patients_without_hours, prepare_data
from sepsis.graphs import build_adjacency
from sepsis.models import build_model
from sepsis.training import predict
from sepsis.utils import save_json


def main():
    # Same preparation as training (sepsis.data.prepare) with the default, pre-onset config.
    cfg = load_config("configs/default.yaml")
    assert cfg["data"].get("pre_onset_only"), "configs/default.yaml must set data.pre_onset_only: true"
    patients, splits, info = prepare_data(cfg)
    report = {"hours_at_or_after_onset_excluded": info["hours_at_or_after_onset_excluded"],
              "patients_without_prediction_hours_removed": info["patients_without_prediction_hours_removed"],
              "splits": {}}

    # A septic patient with onset at hour 0 has no hour to predict from: prepare_data must drop it and
    # the training sampler must not fail on it.
    first = splits["train"][0]
    fake = {**patients[first], "t_sepsis": 0}
    probe = {"onset0": fake, first: patients[first]}
    apply_pre_onset_cut({"onset0": fake})
    assert n_hours(fake) == 0
    assert all(pid != "onset0" for pid, _ in SepsisWindowDataset(probe, ["onset0", first], seed=0).index)
    assert len(PatientSequenceDataset(probe, ["onset0"])) == 0
    kept, removed = drop_patients_without_hours(probe, {"train": ["onset0", first], "seed": 0})
    assert kept == {"train": [first], "seed": 0} and removed == {"train": 1}
    report["onset_at_hour0_handled"] = True

    for sp in ("train", "val", "test_A", "test_B"):
        ids = splits[sp]
        assert all(n_hours(patients[p]) > 0 for p in ids), f"{sp}: patient with no pre-onset hours not removed"
        bad = sum(1 for p in ids if patients[p]["t_sepsis"] >= 0 and n_hours(patients[p]) > patients[p]["t_sepsis"])
        seq = PatientSequenceDataset(patients, ids)
        hours = np.array([t for _, _, t in seq.index])
        ts = np.array([patients[pid]["t_sepsis"] for _, pid, _ in seq.index])
        lab = np.array([patients[pid]["label"][t] for _, pid, t in seq.index])
        septic = ts >= 0
        assert bad == 0 and not (septic & (hours >= ts)).any(), f"{sp}: window at/after onset"
        assert ((lab == 1) == (septic & (hours >= ts - 6))).all(), f"{sp}: positives are not exactly onset-6..onset-1"
        report["splits"][sp] = {"windows": int(len(hours)), "positive_windows": int(lab.sum()),
                                "septic_patients": int(len({pid for _, pid, _ in seq.index if patients[pid]["t_sepsis"] >= 0})),
                                "max_window_end_minus_onset": int((hours[septic] - ts[septic]).max()) if septic.any() else None}
        if sp == "train":
            tr = SepsisWindowDataset(patients, ids, seed=0)
            assert all(t < patients[pid]["t_sepsis"] for pid, t in tr.index if patients[pid]["t_sepsis"] >= 0)
            report["splits"][sp]["train_sampler_ok"] = True

    # Empirical: corrupt everything from onset onwards, predictions must be bit-identical.
    rng = np.random.default_rng(0)
    ids = [p for p in splits["test_A"] if patients[p]["t_sepsis"] >= 0][:150]
    corrupted = {}
    for p in ids:
        rec = copy.deepcopy(patients[p])
        ts = rec["t_sepsis"]
        for k in ("x", "mask", "delta_n", "s"):
            rec[k][ts:] = rng.normal(0, 50, size=rec[k][ts:].shape).astype(rec[k].dtype)
        corrupted[p] = rec
    torch.manual_seed(0)
    report["perturbation_test"] = {}
    for exp in ("transformer", "gat_transformer"):
        cfg = load_config(f"configs/experiments/{exp}.yaml")
        adj = build_adjacency("learned") if exp != "transformer" else None
        model = build_model(cfg, adj).eval()
        a = predict(model, PatientSequenceDataset(patients, ids), 1024, "cpu")
        b = predict(model, PatientSequenceDataset(corrupted, ids), 1024, "cpu")
        diffs = {k: float(np.abs(a[k] - b[k]).max()) for k in ("pred_risk", "pred_onset", "pred_vitals")}
        assert all(v == 0.0 for v in diffs.values()), f"{exp}: predictions changed {diffs}"
        report["perturbation_test"][exp] = {"patients": len(ids), "windows": int(len(a["pred_risk"])),
                                            "max_abs_change": diffs}
    out = Path("results/pre_onset")
    out.mkdir(parents=True, exist_ok=True)
    save_json(report, out / "leakage_check.json")
    print(report)
    print("PASS: no window ends at/after onset; predictions unchanged when post-onset data is replaced by noise")


if __name__ == "__main__":
    main()
