#!/usr/bin/env python
"""Exp 2 DENSE, stage 3 (LIGHT/CPU, no torch): informative figures of the early topological rearrangement.

    uv run python scripts/run_exp2_dense_viz.py --config configs/exp2_tinyllama_dense.yaml

Reads results/summaries/<name>.parquet + cached diagrams and writes four figures to
results/figures/<base>/dense_early/  (where <base> = <name> minus the trailing '_dense'):
  evolution_multi.png : small-multiples of key features vs step (3 runs, bootstrap 95% CI bands)
  velocity_fine.png   : Wasserstein H0/H1 velocity between consecutive 5-step checkpoints *when* it bursts
  reorg_heatmap.png   : 41 features x step, z-scored per feature the "reorganization map" (what moves when)
  pca_trajectory.png  : 2D PCA path of the per-step 41-feature fingerprint the early journey

Design follows multivariate-time-series viz best practice: small multiples for a few series, a heatmap
for the full high-dimensional fingerprint, and a rate-of-change (velocity) curve to localize the burst.
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from phlatent.analysis import dynamics as dyn  # noqa: E402
from phlatent.analysis.pca import pca_summaries  # noqa: E402
from phlatent.config import load_exp2  # noqa: E402
from phlatent.topology import FEATURE_NAMES  # noqa: E402
from phlatent.viz import dynamics_plots as dp  # noqa: E402

KEY_FEATURES = ["h0_persistence_entropy", "h1_n_bars", "h1_pers_sum", "h0_death_mean"]
RUN_COLORS = {"helpful": "#1b9e77", "harmless": "#d95f02", "mixed": "#7570b3"}


def _per_step_matrix(df, run, cond, layer, features, steps):
    """(len(features), len(steps)) of per-step feature means for one run."""
    sub = df[(df.run == run) & (df.condition == cond) & (df.layer == layer)]
    return np.array([[sub[sub.step == s][f].mean() for s in steps] for f in features])


def _evolution_multi(df, runs, cond, layer, out):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, feat in zip(axes.ravel(), KEY_FEATURES):
        for run in runs:
            steps, mean, lo, hi = dyn.trajectory_with_ci(df, feat, run, cond, layer)
            c = RUN_COLORS.get(run, "#444")
            ax.plot(steps, mean, "-o", ms=3, color=c, label=run)
            ax.fill_between(steps, lo, hi, color=c, alpha=0.18)
        ax.set_title(feat)
        ax.set_xlabel("training step")
        ax.set_ylabel(feat)
    axes.ravel()[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Early dynamics, densely sampled (every 5 steps) — {cond}, layer {layer}")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _reorg_heatmap(df, runs, cond, layer, steps, out):
    fig, axes = plt.subplots(1, len(runs), figsize=(4 * len(runs) + 1.5, 10), sharey=True)
    axes = np.atleast_1d(axes)
    im = None
    for ax, run in zip(axes, runs):
        M = _per_step_matrix(df, run, cond, layer, FEATURE_NAMES, steps)  # (41, n_steps)
        mu = M.mean(axis=1, keepdims=True)
        sd = M.std(axis=1, keepdims=True)
        sd[sd == 0] = 1.0
        Z = (M - mu) / sd
        im = ax.imshow(Z, aspect="auto", cmap="RdBu_r", vmin=-2, vmax=2)
        ax.set_title(run)
        ax.set_xticks(range(len(steps)), [str(s) for s in steps], rotation=90, fontsize=6)
        ax.set_xlabel("training step")
    axes[0].set_yticks(range(len(FEATURE_NAMES)), FEATURE_NAMES, fontsize=4.5)
    if im is not None:
        fig.colorbar(im, ax=list(axes), label="z-score (per feature, across steps)", shrink=0.55)
    fig.suptitle(f"Topological reorganisation map — {cond}, layer {layer}\n(each row z-scored across the window; colour = standardised deviation)")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _velocity_fine(diagrams, runs, cond, layer, out):
    vel_by_run = {}
    for run in runs:
        if run not in diagrams:
            continue
        cache = diagrams[run]
        steps = sorted({k[0] for k in cache if k[1] == cond and k[2] == layer})
        dbs = {s: cache[(s, cond, layer)]["full"] for s in steps}
        vel_by_run[run] = {h: dyn.run_velocity(dbs, h) for h in (0, 1)}
    if vel_by_run:
        dp.plot_velocity(vel_by_run, out, title=f"Topological velocity, densely sampled — {cond}, layer {layer}")
        return True
    return False


def _pca_trajectory(df, runs, cond, layer, steps, out):
    mats, idx = [], {}
    for run in runs:
        m = _per_step_matrix(df, run, cond, layer, FEATURE_NAMES, steps).T  # (n_steps, 41)
        idx[run] = (sum(len(x) for x in mats), sum(len(x) for x in mats) + len(m))
        mats.append(m)
    coords, _ = pca_summaries(np.vstack(mats), 2)  # shared PC space across runs
    coords_by_run = {run: (np.array(steps), coords[a:b]) for run, (a, b) in idx.items()}
    dp.plot_centroid_trajectory(coords_by_run, out, title=f"PCA path of the 41-feature fingerprint — {cond}, L{layer}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    cfg = load_exp2(ap.parse_args().config)
    res = Path(cfg.results_dir)

    df = pd.read_parquet(res / "summaries" / f"{cfg.name}.parquet")
    runs = sorted(df["run"].unique())
    layers = sorted(int(x) for x in df["layer"].unique())
    layer = layers[-2] if len(layers) >= 2 else layers[-1]
    conds = list(df["condition"].unique())
    cond = "harmful" if "harmful" in conds else conds[0]
    steps = sorted(int(s) for s in df["step"].unique())

    base = cfg.name[: -len("_dense")] if cfg.name.endswith("_dense") else cfg.name
    figdir = res / "figures" / base / "dense_early"
    figdir.mkdir(parents=True, exist_ok=True)
    print(f"[dense-viz] {cfg.name}: runs={runs} layer={layer} cond={cond} steps={steps}")

    _evolution_multi(df, runs, cond, layer, figdir / "evolution_multi.png")
    _reorg_heatmap(df, runs, cond, layer, steps, figdir / "reorg_heatmap.png")
    _pca_trajectory(df, runs, cond, layer, steps, figdir / "pca_trajectory.png")

    ddir = Path(cfg.activations_dir) / cfg.name / "diagrams"
    diagrams = {}
    for run in runs:
        p = ddir / f"{run}.pkl"
        if p.exists():
            with open(p, "rb") as f:
                diagrams[run] = pickle.load(f)
    if not _velocity_fine(diagrams, runs, cond, layer, figdir / "velocity_fine.png"):
        print("[dense-viz] no cached diagrams -> skipped velocity_fine")

    print(f"[dense-viz] figures -> {figdir}")


if __name__ == "__main__":
    main()
