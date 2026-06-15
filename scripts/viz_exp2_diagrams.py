#!/usr/bin/env python
"""Render persistence diagrams + barcodes from CACHED Exp 2 diagrams. No recompute, no model reload.

    uv run python scripts/viz_exp2_diagrams.py --names exp2_tinyllama exp2_gemma

Reads activations/exp2/<name>/diagrams/<run>.pkl (written by run_exp2_track) and writes figures to
results/figures/<name>/diagrams/. Shows the base (step 0) vs final checkpoint topology per run at the
headline layer, so the (small) training-induced drift is visible.
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

H_COLORS = {0: "#2c7fb8", 1: "#d95f0e"}


def _finite(dgm) -> np.ndarray:
    dgm = np.asarray(dgm, dtype=float)
    if dgm.size == 0:
        return dgm.reshape(0, 2)
    return dgm[np.isfinite(dgm[:, 1])]


def _xmax(diagram_sets) -> float:
    vals = [_finite(d[k])[:, 1] for d in diagram_sets for k in (0, 1) if len(d) > k and _finite(d[k]).size]
    return (max((v.max() for v in vals if v.size), default=1.0)) * 1.05


def plot_pd_pair(dgms0, dgmsF, path: Path, title: str) -> None:
    m = _xmax([dgms0, dgmsF])
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharex=True, sharey=True)
    for ax, (label, dgms) in zip(axes, [("step 0 (base)", dgms0), ("final", dgmsF)]):
        ax.plot([0, m], [0, m], color="gray", lw=0.8, ls="--")
        for k in (0, 1):
            d = _finite(dgms[k]) if len(dgms) > k else np.empty((0, 2))
            if d.size:
                ax.scatter(d[:, 0], d[:, 1], s=14, alpha=0.7, color=H_COLORS[k], label=f"H{k}")
        ax.set_title(label)
        ax.set_xlabel("birth")
        ax.set_xlim(0, m)
        ax.set_ylim(0, m)
    axes[0].set_ylabel("death")
    axes[0].legend(frameon=False)
    fig.suptitle(title)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_barcode_pair(dgms0, dgmsF, path: Path, title: str) -> None:
    pairs = [("step 0", dgms0), ("final", dgmsF)]
    xmax = _xmax([dgms0, dgmsF])
    fig, axes = plt.subplots(2, 2, figsize=(9, 5))
    for r, (label, dgms) in enumerate(pairs):
        for c, k in enumerate((0, 1)):
            ax = axes[r][c]
            d = _finite(dgms[k]) if len(dgms) > k else np.empty((0, 2))
            d = d[np.argsort(d[:, 0])] if d.size else d
            for i, (b, dd) in enumerate(d):
                ax.plot([b, dd], [i, i], lw=1.0, color=H_COLORS[k])
            ax.set_xlim(0, xmax)
            ax.set_ylabel(f"{label}\nbar idx" if c == 0 else "")
            if r == 0:
                ax.set_title(f"H{k}")
            if r == 1:
                ax.set_xlabel("filtration value")
    fig.suptitle(title)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--names", nargs="+", default=["exp2_tinyllama", "exp2_gemma"])
    ap.add_argument("--activations_dir", default="activations/exp2")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--condition", default="harmful")
    args = ap.parse_args()

    for name in args.names:
        ddir = Path(args.activations_dir) / name / "diagrams"
        if not ddir.exists():
            print(f"[viz] skip {name} (no cached diagrams)")
            continue
        outdir = Path(args.results_dir) / "figures" / name / "diagrams"
        for pkl in sorted(ddir.glob("*.pkl")):
            run = pkl.stem
            with open(pkl, "rb") as f:
                cache = pickle.load(f)
            keys = [k for k in cache if k[1] == args.condition]
            if not keys:
                continue
            steps = sorted({k[0] for k in keys})
            layers = sorted({k[2] for k in keys})
            L = layers[-2] if len(layers) >= 2 else layers[-1]
            s0, sF = steps[0], steps[-1]
            d0 = cache[(s0, args.condition, L)]["full"]
            dF = cache[(sF, args.condition, L)]["full"]
            plot_pd_pair(d0, dF, outdir / f"pd_{run}_L{L}.png",
                         f"{name} {run}: persistence diagram, {args.condition} L{L} (step {s0} vs {sF})")
            plot_barcode_pair(d0, dF, outdir / f"barcode_{run}_L{L}.png",
                              f"{name} {run}: barcodes, {args.condition} L{L} (step {s0} vs {sF})")
            print(f"[viz] {name}/{run}: pd + barcode (L{L}, steps {s0}->{sF})")
    print("[viz] done")


if __name__ == "__main__":
    main()
