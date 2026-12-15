"""Calibration of the risk head on Hospital A (test_A) and the held-out Hospital B (test_B).

Per model, mean ± std over seeds: Brier, ECE, calibration slope/intercept (logistic recalibration;
perfect = 1 / 0), mean predicted risk vs observed prevalence, and the same after Platt scaling
fitted on Hospital A validation only (no Hospital B data is used for recalibration).
Reliability curves (equal-count deciles, averaged over seeds) for the temporal and graph models.

    python scripts/calibration_report.py            # results/pre_onset -> results/pre_onset/calibration/
"""
import argparse
from pathlib import Path

import _bootstrap_path  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sepsis.utils import load_json

PLOT_MODELS = ["transformer", "gat_transformer", "gat_clinical_prior", "gat_correlation", "gat_none"]
LABELS = {"transformer": "Transformer", "gat_transformer": "GAT (learned)", "gat_clinical_prior": "GAT (clinical prior)",
          "gat_correlation": "GAT (correlation)", "gat_none": "GAT (no edges)"}
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00"]   # Okabe-Ito, colour-blind safe
MARKERS = ["o", "s", "^", "D", "v"]
COLS = [("AUROC", "risk", "auroc", 3), ("AUPRC", "risk", "auprc", 3), ("Brier", "risk", "brier", 4),
        ("ECE", "risk", "ece", 4), ("Slope", "risk", "calibration_slope", 2),
        ("Intercept", "risk", "calibration_intercept", 2), ("Mean pred.", "risk", "mean_pred", 3),
        ("Prevalence", "risk", "prevalence", 4),
        ("ECE recal.", "risk_recalibrated", "ece", 4), ("Slope recal.", "risk_recalibrated", "calibration_slope", 2),
        ("Intercept recal.", "risk_recalibrated", "calibration_intercept", 2)]


def fmt(v, d):
    v = [x for x in v if x is not None and np.isfinite(x)]
    if not v:
        return "–"
    return f"{np.mean(v):.{d}f}" + (f" ± {np.std(v):.{d}f}" if len(v) > 1 else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/pre_onset")
    a = ap.parse_args()
    res = Path(a.results)
    out = res / "calibration"
    out.mkdir(parents=True, exist_ok=True)
    runs = {}
    for f in sorted(res.glob("*/seed*/metrics.json")):
        m = load_json(f)
        if "risk" in m.get("test_B", {}) and "risk_recalibrated" in m["test_B"]:
            runs.setdefault(f.parent.parent.name, []).append(m)
    order = PLOT_MODELS + sorted(e for e in runs if e not in PLOT_MODELS)

    md = ["# Risk calibration (pre-onset protocol)", "",
          "Risk = probability that sepsis onset occurs within the next 6 h, scored only on hours before onset. "
          "Slope/intercept: logistic recalibration of the outcome on logit(predicted risk); perfect calibration is "
          "slope 1, intercept 0 (intercept < 0 = risk over-estimated; slope < 1 = predictions too extreme). "
          "'Recal.' = Platt scaling fitted on Hospital A validation and applied unchanged to both test sets; "
          "it is monotone, so AUROC/AUPRC are unchanged. Mean ± std over seeds.", ""]
    for split, title in (("test_B", "Hospital B (held-out hospital)"), ("test_A", "Hospital A test")):
        md += [f"## {title}", "", "| Model | Seeds | " + " | ".join(c[0] for c in COLS) + " |",
               "|---|---|" + "--:|" * len(COLS)]
        for e in order:
            if e not in runs:
                continue
            ms = runs[e]
            md.append(f"| {e} | {len(ms)} | " + " | ".join(
                fmt([m[split].get(g, {}).get(k) for m in ms], d) for _, g, k, d in COLS) + " |")
        md.append("")
    (out / "calibration.md").write_text("\n".join(md))

    fig, axes = plt.subplots(2, 2, figsize=(11, 10), constrained_layout=True)
    for col, split in enumerate(("test_A", "test_B")):
        for row, group in enumerate(("risk", "risk_recalibrated")):
            ax = axes[row, col]
            lo = 1e-3
            ax.plot([lo, 1], [lo, 1], color="#888888", lw=1, ls="--", label="perfect calibration")
            for i, e in enumerate(m for m in PLOT_MODELS if m in runs):
                rel = [m[split][group]["reliability"] for m in runs[e]]
                x = np.mean([r["mean_pred"] for r in rel], 0)
                y = np.mean([r["observed"] for r in rel], 0)
                ax.plot(x, np.maximum(y, lo), color=COLORS[i], marker=MARKERS[i], ms=6, lw=2,
                        label=f"{LABELS[e]} ({len(rel)} seed{'s' if len(rel) > 1 else ''})")
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_xlim(lo, 1); ax.set_ylim(lo, 1)
            ax.grid(alpha=0.25, lw=0.5)
            ax.set_xlabel("mean predicted risk (decile of hours)")
            ax.set_ylabel("observed rate of onset within 6 h")
            name = "Hospital A test" if split == "test_A" else "Hospital B (held out)"
            ax.set_title(f"{name}: {'raw' if group == 'risk' else 'Platt-recalibrated on A val'}", fontsize=10)
    axes[0, 0].legend(fontsize=8, loc="upper left")
    fig.savefig(out / "reliability.png", dpi=150)
    plt.close(fig)
    print(f"-> {out}/calibration.md, {out}/reliability.png")


if __name__ == "__main__":
    main()
