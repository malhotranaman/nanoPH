#!/usr/bin/env python
"""Exp 2 DENSE cross-model comparison (LIGHT/CPU, no torch): how the early reorganization differs
across the four models. Reads the dense summaries + cached diagrams and writes, to
results/figures/exp2_dense_compare/ :
  reorg_grid.png       : faceted 4-panel reorganization map (one per model), z-scored per feature,
                         ONE shared diverging color scale + identical feature rows -> the early
                         "warm band" shifts earlier as model size grows.
  peakstep_summary.png : 41 features x 4 models, color = step each feature peaks (darker = earlier)
                         -> the size-dependent timing shift in one compact map.
  velocity_compare.png : H0/H1 Wasserstein velocity, normalized per model, overlaid -> peak *timing*
                         comparable across models (magnitudes are scale-dependent, so we normalize).
and results/metrics/exp2_dense_peak_timing.csv (argmax-velocity step per model/run/homology).

    uv run python scripts/run_exp2_dense_compare.py
"""
from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from phlatent.analysis.dynamics import run_velocity  # noqa: E402
from phlatent.topology import FEATURE_NAMES  # noqa: E402

MODELS = [("tinyllama", "TinyLlama-1.1B", "base"), ("gemma", "Gemma-3-1B", "base"),
          ("phi3", "Phi-3-mini-3.8B", "instruct"), ("mistral", "Mistral-7B", "base")]
COND = "harmful"
RUN = "harmless"          # representative run for the cross-model maps
RES = Path("results")
OUT = RES / "figures" / "exp2_dense_compare"
COLORS = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a"]


def _load_df(mdl):
    p = RES / "summaries" / f"exp2_{mdl}_dense.parquet"
    if not p.exists():
        return None, None, None
    df = pd.read_parquet(p)
    L = sorted(int(x) for x in df.layer.unique())[-2]
    steps = sorted(int(s) for s in df.step.unique())
    return df, L, steps


def _diagrams(mdl, run):
    p = Path("activations/exp2") / f"exp2_{mdl}_dense" / "diagrams" / f"{run}.pkl"
    if not p.exists():
        return None
    with open(p, "rb") as f:
        return pickle.load(f)


def _zmatrix(df, run, L, steps):
    sub = df[(df.run == run) & (df.condition == COND) & (df.layer == L)]
    M = np.array([[sub[sub.step == s][f].mean() for s in steps] for f in FEATURE_NAMES])
    mu = M.mean(1, keepdims=True); sd = M.std(1, keepdims=True); sd[sd == 0] = 1.0
    return (M - mu) / sd


def _vel_peak_steps(df, run, L, steps):
    """Per feature, the step at which it *moves* fastest = argmax of the abs first difference of the
    z-scored trajectory. Plotted at the later step of each consecutive pair; excludes the step-0
    baseline (which otherwise dominates a raw |z| argmax)."""
    Z = _zmatrix(df, run, L, steps)            # (41, nsteps)
    D = np.abs(np.diff(Z, axis=1))             # (41, nsteps-1)
    later = np.array(steps[1:])
    return later[np.argmax(D, axis=1)]


def reorg_grid(data):
    fig, axes = plt.subplots(1, len(data), figsize=(3.3 * len(data) + 1.5, 10), sharey=True)
    axes = np.atleast_1d(axes); im = None
    for ax, (_, disp, start, df, L, steps) in zip(axes, data):
        im = ax.imshow(_zmatrix(df, RUN, L, steps), aspect="auto", cmap="RdBu_r", vmin=-2, vmax=2)
        ax.set_title(f"{disp}\n({start}, L{L})", fontsize=8)
        ax.set_xticks(range(len(steps)), [str(s) for s in steps], rotation=90, fontsize=5)
        ax.set_xlabel("training step")
    axes[0].set_yticks(range(len(FEATURE_NAMES)), FEATURE_NAMES, fontsize=4.5)
    if im is not None:
        fig.colorbar(im, ax=list(axes), label="z-score (per feature, across the window)", shrink=0.5)
    fig.suptitle(f"Early topological reorganisation across models — {RUN} run, {COND} eval\n"
                 "(rows aligned; shared scale; the early warm band shifts earlier as size grows)")
    fig.savefig(OUT / "reorg_grid.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def peakstep_summary(data):
    P = np.full((len(FEATURE_NAMES), len(data)), np.nan)
    for j, (_, _, _, df, L, steps) in enumerate(data):
        P[:, j] = _vel_peak_steps(df, RUN, L, steps)
    fig, ax = plt.subplots(figsize=(5.5, 10))
    im = ax.imshow(P, aspect="auto", cmap="viridis", vmin=5, vmax=40)
    ax.set_yticks(range(len(FEATURE_NAMES)), FEATURE_NAMES, fontsize=4.5)
    fig.colorbar(im, ax=ax, label="step of fastest change  (darker = earlier)")
    med = np.nanmedian(P, axis=0)
    ax.set_xticks(range(len(data)),
                  [f"{d[1]}\n({d[2]})\nmed={int(m)}" for d, m in zip(data, med)], rotation=30, ha="right", fontsize=7)
    ax.set_title("When each feature moves fastest, per model\n(per-feature velocity peak; larger models skew earlier)")
    fig.savefig(OUT / "peakstep_summary.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def velocity_compare(data):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for hom, ax in zip((0, 1), axes):
        for c, (mdl, disp, start, _, L, steps) in zip(COLORS, data):
            cache = _diagrams(mdl, RUN)
            if cache is None:
                continue
            dbs = {s: cache[(s, COND, L)]["full"] for s in steps if (s, COND, L) in cache}
            vs, vv = run_velocity(dbs, hom)
            if len(vv) and np.max(vv) > 0:
                ax.plot(vs, vv / np.max(vv), "-o", ms=3, color=c, label=f"{disp} ({start})")
        ax.set_title(f"H{hom} velocity (normalised per model)")
        ax.set_xlabel("training step"); ax.set_ylabel("velocity / max")
    axes[0].legend(frameon=False, fontsize=7)
    fig.suptitle(f"Reorganisation timing across models — {RUN} run (normalised; peak position is comparable)")
    fig.savefig(OUT / "velocity_compare.png", dpi=150, bbox_inches="tight"); plt.close(fig)


def peak_timing_csv(data):
    rows = []
    for mdl, _, start, _, L, steps in data:
        for run in ["helpful", "harmless", "mixed"]:
            cache = _diagrams(mdl, run)
            if cache is None:
                continue
            dbs = {s: cache[(s, COND, L)]["full"] for s in steps if (s, COND, L) in cache}
            for hom in (0, 1):
                vs, vv = run_velocity(dbs, hom)
                if len(vv):
                    rows.append({"model": mdl, "start": start, "run": run, "hom": f"H{hom}",
                                 "layer": L, "peak_step": int(vs[int(np.argmax(vv))]),
                                 "peak_velocity": round(float(np.max(vv)), 3)})
    out = RES / "metrics" / "exp2_dense_peak_timing.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"[dense-compare] peak-timing -> {out}")
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = []
    for mdl, disp, start in MODELS:
        df, L, steps = _load_df(mdl)
        if df is None:
            print(f"[dense-compare] skip {mdl} (no dense summaries)")
            continue
        data.append((mdl, disp, start, df, L, steps))
    if not data:
        print("[dense-compare] no dense data found"); return
    reorg_grid(data)
    peakstep_summary(data)
    velocity_compare(data)
    tbl = peak_timing_csv(data)
    print(f"[dense-compare] figures -> {OUT}")
    if len(tbl):
        print("\n=== peak-velocity step (median over runs) ===")
        print(tbl.groupby(["model", "start", "hom"])["peak_step"].median().reset_index().to_string(index=False))


if __name__ == "__main__":
    main()
