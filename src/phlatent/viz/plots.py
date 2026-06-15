"""Matplotlib figures for the report. Pure (no torch). Headless (Agg) so it runs anywhere."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

_COLORS = {"clean": "#2c7fb8", "adversarial": "#d95f0e"}


def _save(fig, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_pca(coords, labels, path, title="PCA of barcode summaries") -> Path:
    labels = np.asarray(labels)
    fig, ax = plt.subplots(figsize=(5, 4))
    for lab in np.unique(labels):
        m = labels == lab
        ax.scatter(coords[m, 0], coords[m, 1], s=20, alpha=0.75,
                   label=str(lab), color=_COLORS.get(str(lab)))
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(title)
    ax.legend(frameon=False)
    return _save(fig, path)


def plot_barcodes(dgms_by_condition: dict, path, title="Persistence barcodes") -> Path:
    """Side-by-side H0/H1 barcodes (rows = conditions, cols = H0/H1)."""
    conditions = list(dgms_by_condition)
    fig, axes = plt.subplots(len(conditions), 2, figsize=(9, 2.4 * len(conditions)), squeeze=False)
    # common x-limit from finite deaths
    finite = [d[:, 1][np.isfinite(d[:, 1])] for dgms in dgms_by_condition.values() for d in dgms if len(d)]
    xmax = max((a.max() for a in finite if a.size), default=1.0) * 1.05
    for r, cond in enumerate(conditions):
        dgms = dgms_by_condition[cond]
        for c, dim in enumerate((0, 1)):
            ax = axes[r][c]
            dgm = np.asarray(dgms[dim]) if len(dgms) > dim else np.empty((0, 2))
            bars = dgm[np.argsort(dgm[:, 0])] if dgm.size else dgm
            for i, (b, d) in enumerate(bars):
                d = xmax if not np.isfinite(d) else d
                ax.plot([b, d], [i, i], lw=1.4, color=_COLORS.get(cond, "k"))
            ax.set_xlim(0, xmax)
            ax.set_ylabel(f"{cond}\nbar index" if c == 0 else "")
            ax.set_title(f"H{dim}" if r == 0 else "")
            ax.set_xlabel("filtration value" if r == len(conditions) - 1 else "")
    fig.suptitle(title)
    return _save(fig, path)


def plot_feature_comparison(df, features, path, title="Compression signature (mean +/- SEM)") -> Path:
    """Small multiples: clean vs. adversarial mean for each named feature."""
    fig, axes = plt.subplots(1, len(features), figsize=(2.4 * len(features), 3.2), squeeze=False)
    conds = ["clean", "adversarial"]
    for ax, feat in zip(axes[0], features):
        means = [df[df["condition"] == c][feat].mean() for c in conds]
        sems = [df[df["condition"] == c][feat].std() / max(1, np.sqrt(len(df[df["condition"] == c]))) for c in conds]
        ax.bar(conds, means, yerr=sems, color=[_COLORS[c] for c in conds], capsize=3)
        ax.set_title(feat, fontsize=8)
        ax.tick_params(axis="x", labelrotation=20, labelsize=7)
    fig.suptitle(title)
    return _save(fig, path)
