"""What does the GAT branch attend to, and does the model rely on it?

For each GAT run (and each head snapshot: risk / vitals / onset), on a sample of windows from one split:

1. Mean variable-to-variable attention per layer (averaged over heads), separately for
   pre-onset windows of septic patients (the 12 h before onset) and windows of non-septic patients.
2. Is it more than uniform? Normalised entropy of each query row (1.0 = uniform over its neighbours).
3. Does it follow clinical structure? For the learned (fully connected) graph: attention mass on
   clinical-prior edges vs the mass a uniform row would put there, and top-k edge precision.
4. Does it just follow missingness? Spearman correlation between the attention a variable receives
   and how often it is observed in the window.
5. Does the model use the branch at all? Replace the graph-branch output by its sample mean and
   measure the change in risk AUROC/AUPRC and vitals MAE on the same windows.
6. With several seeds: Spearman correlation of the mean attention maps between seeds (stability).

    python scripts/attention_analysis.py                                   # all gat_* runs in results/pre_onset
    python scripts/attention_analysis.py --runs results/per_task/gat_transformer/seed0 --split test_B

Writes results/pre_onset/attention/: summary.md, summary.json, heatmaps (*.png).
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

import _bootstrap_path  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

from sepsis.constants import DYNAMIC
from sepsis.data.dataset import collate_windows, make_window, n_hours
from sepsis.data.prepare import data_key, prepare_data
from sepsis.graphs.builders import clinical_prior_graph
from sepsis.models import build_model

GROUPS = ("pre_onset", "non_septic")


def sample_windows(patients, ids, cfg, n_per_group, rng):
    d = cfg["data"]
    pre, non = [], []
    for pid in ids:
        rec = patients[pid]
        T, ts = n_hours(rec), rec["t_sepsis"]  # T respects the run's pre-onset cut
        if T <= 0:
            continue
        if ts >= 0:
            pre += [(pid, t) for t in range(max(0, ts - 12), min(ts, T))]
        else:
            non += [(pid, int(t)) for t in rng.integers(0, T, size=2)]
    out = {}
    for g, idx in (("pre_onset", pre), ("non_septic", non)):
        sel = rng.choice(len(idx), size=min(n_per_group, len(idx)), replace=False)
        out[g] = [make_window(patients[idx[i][0]], idx[i][1], d["lookback"], d["horizon"], d["onset_edges"])
                  for i in sel]
    return out


@torch.no_grad()
def run_model(model, windows, batch=512, ablate_graph=False, graph_mean=None):
    model.eval()
    att = None
    outs = {"risk": [], "vitals": []}
    zg_all = []
    for i in range(0, len(windows), batch):
        b = collate_windows(windows[i:i + batch])
        b = {k: v.float() if v.dtype == torch.float64 else v for k, v in b.items()}
        from sepsis.models.heads import window_features
        z_t = model.temporal(window_features(b))
        z_g = model.graph_branch(b)
        zg_all.append(z_g)
        maps = [a.mean(1).sum(0) for a in model.attention_maps()]  # per layer: sum over batch of head-mean
        att = maps if att is None else [x + y for x, y in zip(att, maps)]
        if ablate_graph:
            z_g = graph_mean.expand_as(z_g)
        o = model.heads(model.fuse(torch.cat([z_t, z_g, model.static(b["s"])], -1)))
        for k in outs:
            if k in o:
                outs[k].append(o[k])
    att = [(a / len(windows)).numpy() for a in att]
    return att, {k: torch.cat(v).numpy() for k, v in outs.items() if v}, torch.cat(zg_all).mean(0)


def row_entropy(a, adj):
    """Mean normalised entropy of attention rows (1 = uniform over the allowed neighbours)."""
    deg = adj.sum(1)
    h = -(np.where(a > 0, a * np.log(a + 1e-12), 0)).sum(1)
    ok = deg > 1
    return float(np.mean(h[ok] / np.log(deg[ok]))) if ok.any() else float("nan")


def prior_alignment(a, adj, k=20):
    """Learned (dense) graph only: attention mass on clinical-prior edges vs uniform expectation."""
    prior = clinical_prior_graph()
    off = ~np.eye(len(a), dtype=bool)
    mass = float((a * prior * off).sum() / (a * off).sum())
    uniform = float((prior * off).sum() / off.sum())
    flat = np.where(off, a, -1).ravel()
    top = np.argsort(-flat)[:k]
    prec = float(prior.ravel()[top].mean())
    return {"prior_mass": mass, "prior_mass_uniform": uniform, f"top{k}_precision": prec,
            f"top{k}_edges": [f"{DYNAMIC[t // len(a)]}->{DYNAMIC[t % len(a)]}" for t in top[:10]]}


def heatmap(mats, titles, path, diverging=False, suptitle=""):
    fig, axes = plt.subplots(1, len(mats), figsize=(6.2 * len(mats), 6), constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, m, t in zip(axes, mats, titles):
        if diverging:
            v = np.abs(m).max() or 1.0
            im = ax.imshow(m, cmap="RdBu_r", vmin=-v, vmax=v)
        else:
            im = ax.imshow(m, cmap="Blues", vmin=0)
        ax.set_xticks(range(len(DYNAMIC)), DYNAMIC, rotation=90, fontsize=6)
        ax.set_yticks(range(len(DYNAMIC)), DYNAMIC, fontsize=6)
        ax.set_xlabel("attends to (key)", fontsize=8)
        ax.set_ylabel("query variable", fontsize=8)
        ax.set_title(t, fontsize=9)
        fig.colorbar(im, ax=ax, shrink=0.7)
    if suptitle:
        fig.suptitle(suptitle, fontsize=10)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/pre_onset")
    ap.add_argument("--runs", nargs="*", default=None, help="run dirs; default all gat_*/seed* (24 h lookback)")
    ap.add_argument("--split", default="test_A")
    ap.add_argument("--snapshots", nargs="*", default=["risk", "vitals"])
    ap.add_argument("--n", type=int, default=4000, help="windows per group")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    results = Path(a.results)
    out = Path(a.out or results / "attention")
    out.mkdir(parents=True, exist_ok=True)
    runs = [Path(r) for r in a.runs] if a.runs else sorted(
        p.parent for p in results.glob("gat_*/seed*/best_risk.pt")
        if p.parent.parent.name in ("gat_transformer", "gat_clinical_prior", "gat_correlation", "gat_none", "gat_random", "gatv2"))
    torch.set_grad_enabled(False)

    # Each run is analysed on its own prepared data (clipping, input ablations, pre-onset cut, as in
    # training), rebuilt from the run's saved config. Runs are grouped by that preparation so the
    # 0.8 GB patient file is loaded once per distinct setup, and only one copy is held at a time.
    cfgs = {run: yaml.safe_load(open(run / "config.yaml")) for run in runs}
    runs = sorted(runs, key=lambda r: (data_key(cfgs[r]), str(r)))
    prepared_key, patients, splits = None, None, None

    summary, maps_by_exp = [], {}
    for run in runs:
        cfg = cfgs[run]
        if data_key(cfg) != prepared_key:
            patients = splits = None
            patients, splits, _ = prepare_data(cfg)
            prepared_key = data_key(cfg)
        exp, seed = run.parent.name, cfg["train"]["seed"]
        epochs = json.load(open(run / "history.json"))["best_epoch_per_task"]
        adj = np.load(run / "adjacency.npy")
        win = sample_windows(patients, splits[a.split], cfg, a.n, np.random.default_rng(0))
        empty = [g for g in GROUPS if not win[g]]
        if empty:  # every comparison below needs windows from both groups
            print(f"skipping {run}: no {' or '.join(empty)} windows in {a.split}", flush=True)
            continue
        obs = {g: np.mean([w["m"].mean(0) for w in ws], 0) for g, ws in win.items()}  # per-variable observed rate
        for snap in a.snapshots:
            model = build_model(cfg, adj)
            model.load_state_dict(torch.load(run / f"best_{snap}.pt", map_location="cpu"))
            res = {"experiment": exp, "seed": seed, "snapshot": snap, "epoch": epochs.get(snap),
                   "split": a.split, "graph": cfg["model"].get("graph"), "edges": int(adj.sum()),
                   "data_prep": dict(zip(("processed_dir", "clip_inputs", "use_mask", "use_delta", "use_static",
                                          "pre_onset_only"), prepared_key))}
            att, preds = {}, {}
            for g, ws in win.items():
                att[g], preds[g], _ = run_model(model, ws)
            # graph-branch reliance: mean-ablate z_g on all sampled windows
            allw = win["pre_onset"] + win["non_septic"]
            _, base, zg_mean = run_model(model, allw)
            _, abl, _ = run_model(model, allw, ablate_graph=True, graph_mean=zg_mean)
            y = np.array([w["y_risk"] for w in allw])
            if "risk" in base and 0 < y.sum() < len(y):
                res["auroc"], res["auroc_graph_ablated"] = roc_auc_score(y, base["risk"]), roc_auc_score(y, abl["risk"])
                res["auprc"], res["auprc_graph_ablated"] = (average_precision_score(y, base["risk"]),
                                                            average_precision_score(y, abl["risk"]))
            if "vitals" in base:
                yv = np.stack([w["y_vitals"] for w in allw]); mv = np.stack([w["y_vitals_mask"] for w in allw])
                mae = lambda p: float((np.abs(p - yv) * mv).sum() / mv.sum())  # noqa: E731  (normalised units)
                res["vitals_mae_norm"], res["vitals_mae_norm_graph_ablated"] = mae(base["vitals"]), mae(abl["vitals"])
            for layer in range(len(att["pre_onset"])):
                for g in GROUPS:
                    A = att[g][layer]
                    res[f"L{layer + 1}_{g}_entropy"] = row_entropy(A, adj)
                    recv = (A * ~np.eye(len(A), dtype=bool)).sum(0)
                    if adj.sum() > len(adj):
                        res[f"L{layer + 1}_{g}_spearman_recv_vs_observed"] = float(spearmanr(recv, obs[g])[0])
                if cfg["model"].get("graph") == "learned":
                    res[f"L{layer + 1}_prior"] = prior_alignment(att["non_septic"][layer], adj)
                diff = att["pre_onset"][layer] - att["non_septic"][layer]
                top = np.argsort(-np.abs(diff).ravel())[:8]
                res[f"L{layer + 1}_top_changes_pre_onset"] = [
                    f"{DYNAMIC[t // len(diff)]}->{DYNAMIC[t % len(diff)]} {diff.ravel()[t]:+.3f}" for t in top]
            tag = f"{exp}_seed{seed}_{snap}_{a.split}"
            if adj.sum() > len(adj):  # identity graph: attention is trivially 1 on the diagonal
                L = len(att["pre_onset"])
                heatmap([att["non_septic"][i] for i in range(L)], [f"layer {i + 1}, non-septic" for i in range(L)],
                        out / f"{tag}_attention.png", suptitle=f"{exp} seed {seed}, {snap} snapshot (epoch {res['epoch']}), {a.split}")
                heatmap([att["pre_onset"][i] - att["non_septic"][i] for i in range(L)],
                        [f"layer {i + 1}: pre-onset − non-septic" for i in range(L)],
                        out / f"{tag}_diff.png", diverging=True, suptitle=f"{exp} seed {seed}, {snap} snapshot")
            maps_by_exp.setdefault((exp, snap), {})[seed] = np.stack(att["non_septic"])
            summary.append(res)
            print(json.dumps(res, default=float), flush=True)

    stability = []
    for (exp, snap), by_seed in maps_by_exp.items():
        for s1, s2 in combinations(sorted(by_seed), 2):
            off = ~np.eye(by_seed[s1].shape[-1], dtype=bool)
            rho = [float(spearmanr(by_seed[s1][l][off], by_seed[s2][l][off])[0]) for l in range(len(by_seed[s1]))]
            stability.append({"experiment": exp, "snapshot": snap, "seeds": [s1, s2], "spearman_per_layer": rho})

    json.dump({"runs": summary, "seed_stability": stability}, open(out / f"summary_{a.split}.json", "w"),
              indent=1, default=float)
    md = [f"# GAT attention analysis ({a.split}, {a.n} windows per group)", "",
          "Entropy: mean normalised row entropy, 1 = uniform over allowed neighbours. "
          "ρ(recv, obs): Spearman between attention a variable receives and its observed rate. "
          "Ablated = graph-branch output replaced by its mean (vitals MAE in normalised units).", "",
          "| Run | Snapshot (ep.) | Entropy L1 / L2 | ρ(recv, obs) L1 / L2 | AUROC → ablated | AUPRC → ablated | Vitals MAE → ablated |",
          "|---|---|---|---|---|---|---|"]
    f = lambda r, k: f"{r[k]:.3f}" if k in r and r[k] == r[k] else "–"  # noqa: E731
    for r in summary:
        md.append(f"| {r['experiment']} s{r['seed']} | {r['snapshot']} ({r['epoch']}) | "
                  f"{f(r, 'L1_non_septic_entropy')} / {f(r, 'L2_non_septic_entropy')} | "
                  f"{f(r, 'L1_non_septic_spearman_recv_vs_observed')} / {f(r, 'L2_non_septic_spearman_recv_vs_observed')} | "
                  f"{f(r, 'auroc')} → {f(r, 'auroc_graph_ablated')} | {f(r, 'auprc')} → {f(r, 'auprc_graph_ablated')} | "
                  f"{f(r, 'vitals_mae_norm')} → {f(r, 'vitals_mae_norm_graph_ablated')} |")
    learned = [r for r in summary if "L1_prior" in r]
    if learned:
        md += ["", "## Learned graph vs clinical prior", "",
               "| Run | Snapshot | Layer | Mass on prior edges | Uniform would give | Top-20 precision | Top edges |",
               "|---|---|---|---|---|---|---|"]
        for r in learned:
            for layer in (1, 2):
                p = r[f"L{layer}_prior"]
                md.append(f"| {r['experiment']} s{r['seed']} | {r['snapshot']} | {layer} | {p['prior_mass']:.3f} | "
                          f"{p['prior_mass_uniform']:.3f} | {p['top20_precision']:.2f} | {', '.join(p['top20_edges'][:5])} |")
    if stability:
        md += ["", "## Seed stability of the mean attention map (Spearman, off-diagonal)", "",
               "| Experiment | Snapshot | Seeds | Layer 1 | Layer 2 |", "|---|---|---|---|---|"]
        for s in stability:
            md.append(f"| {s['experiment']} | {s['snapshot']} | {s['seeds']} | "
                      + " | ".join(f"{x:.2f}" for x in s["spearman_per_layer"]) + " |")
    (out / f"summary_{a.split}.md").write_text("\n".join(md) + "\n")
    print(f"-> {out}/summary_{a.split}.md")


if __name__ == "__main__":
    main()
