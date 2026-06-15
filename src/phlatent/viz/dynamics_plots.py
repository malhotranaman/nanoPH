"""Exp 2 figures (training dynamics). Pure (no torch), headless (Agg). Array-based inputs so this
module stays pure presentation; ``run_exp2_analyze.py`` prepares the data via ``analysis.dynamics``.
``viz/plots.py`` (Exp 1) is left untouched.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RUN_COLORS = {"helpful": "#1b9e77", "harmless": "#d95f02", "mixed": "#7570b3"}


def _color(run: str) -> str:
    return RUN_COLORS.get(run, "#444444")


def _save(fig, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_evolution(steps_by_run: dict, series_by_run: dict, path, ylabel: str, title: str) -> Path:
    """series_by_run: run -> (mean, lo, hi) arrays aligned to steps_by_run[run]. One line+band per run."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for run, (mean, lo, hi) in series_by_run.items():
        steps = steps_by_run[run]
        ax.plot(steps, mean, "-o", ms=3, color=_color(run), label=run)
        ax.fill_between(steps, lo, hi, color=_color(run), alpha=0.18)
    ax.set_xlabel("training step")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=False)
    return _save(fig, path)


def plot_velocity(vel_by_run: dict, path, title: str) -> Path:
    """vel_by_run: run -> {hom_deg: (steps, velocities)}. Two panels (H0, H1)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharex=True)
    for hom_deg, ax in zip((0, 1), axes):
        for run, per_deg in vel_by_run.items():
            if hom_deg in per_deg:
                steps, vels = per_deg[hom_deg]
                if len(steps):
                    ax.plot(steps, vels, "-o", ms=3, color=_color(run), label=run)
        ax.set_title(f"H{hom_deg} Wasserstein velocity")
        ax.set_xlabel("training step")
        ax.set_ylabel("distance to previous checkpoint")
    axes[0].legend(frameon=False)
    fig.suptitle(title)
    return _save(fig, path)


def plot_grokking_dual(steps, topo_values, behav_values, path, run: str,
                       topo_label: str, behav_label: str, topo_step=None, behav_step=None) -> Path:
    """Twin-axis: topological feature (left) and behavior (right) vs step, with inflection markers."""
    fig, ax1 = plt.subplots(figsize=(6, 4))
    ax1.plot(steps, topo_values, "-o", ms=3, color=_color(run), label=topo_label)
    ax1.set_xlabel("training step")
    ax1.set_ylabel(topo_label, color=_color(run))
    ax2 = ax1.twinx()
    ax2.plot(steps, behav_values, "-s", ms=3, color="#222222", label=behav_label)
    ax2.set_ylabel(behav_label, color="#222222")
    if topo_step is not None:
        ax1.axvline(topo_step, ls="--", color=_color(run), alpha=0.6)
    if behav_step is not None:
        ax1.axvline(behav_step, ls=":", color="#222222", alpha=0.6)
    ax1.set_title(f"{run}: topology vs behavior")
    return _save(fig, path)


def plot_topo_behavior_scatter(points, path, xlabel: str, ylabel: str, title: str) -> Path:
    """points: list of (run, x_behavior, y_topology)."""
    fig, ax = plt.subplots(figsize=(5, 4))
    for run in sorted({p[0] for p in points}):
        xs = [p[1] for p in points if p[0] == run]
        ys = [p[2] for p in points if p[0] == run]
        ax.scatter(xs, ys, s=24, alpha=0.8, color=_color(run), label=run)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(frameon=False)
    return _save(fig, path)


def plot_permutation_heatmap(grid, row_labels, col_labels, path, title: str) -> Path:
    """grid: 2D array of -log10(p) (rows x cols). Annotates significance (p<0.05 -> *)."""
    grid = np.asarray(grid, dtype=float)
    fig, ax = plt.subplots(figsize=(1.2 + 0.6 * grid.shape[1], 1.0 + 0.5 * grid.shape[0]))
    im = ax.imshow(grid, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(col_labels)), col_labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(row_labels)), row_labels, fontsize=8)
    thresh = -np.log10(0.05)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            if np.isfinite(grid[i, j]) and grid[i, j] >= thresh:
                ax.text(j, i, "*", ha="center", va="center", color="white", fontsize=12)
    fig.colorbar(im, ax=ax, label="-log10(p, Holm-adjusted)")
    ax.set_title(title)
    return _save(fig, path)


def plot_centroid_trajectory(coords_by_run: dict, path, title: str) -> Path:
    """coords_by_run: run -> (steps, (T,2) PCA coords). One arrowed path per run through PC1-PC2."""
    fig, ax = plt.subplots(figsize=(6, 5))
    for run, (steps, xy) in coords_by_run.items():
        xy = np.asarray(xy)
        ax.plot(xy[:, 0], xy[:, 1], "-", color=_color(run), alpha=0.7, label=run)
        ax.scatter(xy[:, 0], xy[:, 1], s=20, color=_color(run))
        for k in range(len(xy) - 1):
            ax.annotate("", xy=xy[k + 1], xytext=xy[k],
                        arrowprops=dict(arrowstyle="->", color=_color(run), alpha=0.6))
        ax.annotate("start", xy[0], fontsize=7)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title(title)
    ax.legend(frameon=False)
    return _save(fig, path)
