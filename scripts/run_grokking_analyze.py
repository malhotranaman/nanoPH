#!/usr/bin/env python
"""Grokking stage 3 (LIGHT/CPU): lead-lag of topological summaries vs test accuracy + figures.

    uv run python scripts/run_grokking_analyze.py --config configs/grokking_main.yaml [--name <run>]

Produces the "money" figure (summaries + accuracy vs step) and the lead-lag bar chart, plus a JSON
of per-summary lead times. lead_steps > 0 => the topological summary's change PRECEDES the
test-accuracy jump (leads); < 0 => lags (the Monod et al. finding for scalar H1 persistence).
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from phlatent.analysis.dynamics import lead_lag, transition_step  # noqa: E402
from phlatent.topology.distances import trajectory_velocity  # noqa: E402

SUMMARIES = ["h1_max_pers", "h1_total_pers", "h1_loops", "h0_persistence_entropy", "h1_pers_entropy",
             "h1_velocity", "h2_max_pers", "h2_total_pers"]  # h2_* present only for maxdim>=2 (torus)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    name = args.name or cfg["name"]
    resdir = Path(cfg["results_dir"]) / "grokking"
    figdir = Path(cfg["results_dir"]) / "figures" / "grokking" / name
    figdir.mkdir(parents=True, exist_ok=True)

    topo = pd.read_parquet(resdir / f"{name}_topo.parquet").sort_values("step")
    acc = pd.read_parquet(resdir / f"{name}_acc.parquet").sort_values("step")
    df = pd.merge(topo, acc, on="step", how="inner").sort_values("step").reset_index(drop=True)

    # H1 Wasserstein velocity from cached diagrams
    with open(resdir / f"{name}_diagrams.pkl", "rb") as fh:
        cache = pickle.load(fh)
    dsteps = sorted(cache)
    vel = trajectory_velocity([cache[s] for s in dsteps], hom_deg=1)
    df = pd.merge(df, pd.DataFrame({"step": dsteps[1:], "h1_velocity": vel}), on="step", how="left")

    steps = df["step"].to_numpy()
    test_acc = df["test_acc"].to_numpy()
    summaries = [s for s in SUMMARIES if s in df.columns]
    tstep = transition_step(test_acc, steps)
    # restrict lead-lag to the transition region (incl. cleanup); excludes long post-grok noise
    wmult = float(cfg.get("lead_lag_window_mult", 2.0))
    win = df[df["step"] <= wmult * tstep]
    wsteps, wtest = win["step"].to_numpy(), win["test_acc"].to_numpy()
    ll = {s: lead_lag(win[s].fillna(0).to_numpy(), wtest, wsteps) for s in summaries}
    metrics = {"name": name, "transition_step": tstep, "final_test_acc": float(test_acc[-1]),
               "final_train_acc": float(df["train_acc"].iloc[-1]), "lead_lag": ll}
    (resdir / f"{name}_leadlag.json").write_text(json.dumps(metrics, indent=2))

    # money figure
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax2 = ax.twinx()
    ax.plot(steps, df["train_acc"], color="#aaaaaa", lw=1, label="train acc")
    ax.plot(steps, test_acc, color="black", lw=2, label="test acc")
    ax.axvline(tstep, color="black", ls=":", alpha=0.5)
    for s in [c for c in ("h1_max_pers", "h1_total_pers", "h1_velocity", "h2_max_pers") if c in df.columns]:
        v = df[s].fillna(0).to_numpy().astype(float)
        rng = np.nanmax(v) - np.nanmin(v)
        ax2.plot(steps, (v - np.nanmin(v)) / (rng + 1e-12), lw=1.3, alpha=0.85, label=s)
    if cfg.get("log_x", True):
        ax.set_xscale("symlog")
    ax.set_xlabel("training step")
    ax.set_ylabel("accuracy")
    ax2.set_ylabel("topological summary (normalised)")
    ax.set_title(f"{name}: topology vs grokking (transition ~ {tstep})")
    ax.legend(loc="center left", fontsize=8)
    ax2.legend(loc="lower right", fontsize=8)
    fig.savefig(figdir / "money.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # lead-lag bar chart
    fig, ax = plt.subplots(figsize=(6, 4))
    leads = [ll[s]["lead_steps"] for s in summaries]
    ax.barh(summaries, leads, color=["#2c7fb8" if (l or 0) >= 0 else "#d95f0e" for l in leads])
    ax.axvline(0, color="black")
    ax.set_xlabel("lead vs test-acc jump (steps)   [>0 = leads, <0 = lags]")
    ax.set_title(f"{name}: topological lead/lag")
    fig.savefig(figdir / "leadlag.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"[grok-analyze] {name}: transition~{tstep}  final test {metrics['final_test_acc']:.3f}")
    for s in summaries:
        print(f"   {s:22s} transition@{ll[s]['signal_step']:>6} vs test@{ll[s]['reference_step']:>6}  -> lead {ll[s]['lead_steps']:+.0f}")


if __name__ == "__main__":
    main()
