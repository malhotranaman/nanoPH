"""3D and richer topology visualizations (matplotlib Agg, report-grade). Pure (no torch).

- plot_reasoning_walk_3d: per-reasoning-step activation clouds in a shared 3D PCA, coloured by step,
  with the direct-answer cloud overlaid -> visually shows whether CoT *walks* through representation
  space (faithful) or sits at the direct answer (unfaithful). The showcase figure for Exp 3.
- plot_persistence_3d: birth x death x homology-dimension scatter (H0/H1/H2).
- plot_summary_surface: a topological summary as a surface over (series x reasoning step).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from mpl_toolkits.mplot3d import Axes3D  # noqa: E402,F401  (registers 3d projection)
from sklearn.decomposition import PCA  # noqa: E402

H_COLORS = {0: "#2c7fb8", 1: "#d95f0e", 2: "#7570b3"}


def _save(fig, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_reasoning_walk_3d(step_clouds: dict, direct_cloud, path, title="CoT reasoning walk (3D PCA)") -> Path:
    """step_clouds: {step_index: (N, d) array}. direct_cloud: (M, d) or None."""
    steps = sorted(step_clouds)
    stack = [step_clouds[t] for t in steps]
    has_direct = direct_cloud is not None and len(direct_cloud)
    if has_direct:
        stack.append(np.asarray(direct_cloud))
    pca = PCA(n_components=3).fit(np.vstack(stack))
    fig = plt.figure(figsize=(8, 6.5))
    ax = fig.add_subplot(111, projection="3d")
    cmap = plt.get_cmap("viridis")
    centroids = []
    for k, t in enumerate(steps):
        P = pca.transform(step_clouds[t])
        ax.scatter(P[:, 0], P[:, 1], P[:, 2], s=8, alpha=0.18, color=cmap(k / max(1, len(steps) - 1)))
        centroids.append(P.mean(0))
    centroids = np.array(centroids)
    ax.plot(centroids[:, 0], centroids[:, 1], centroids[:, 2], "-o", color="black", lw=1.6, ms=4,
            label="reasoning trajectory (step centroids)")
    if has_direct:
        D = pca.transform(np.asarray(direct_cloud))
        ax.scatter(D[:, 0], D[:, 1], D[:, 2], s=45, color="crimson", marker="X", depthshade=False,
                   label="direct answer (no CoT)")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_zlabel("PC3")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8)
    ax.view_init(elev=22, azim=-60)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=Normalize(steps[0], steps[-1]))
    sm.set_array([])
    fig.colorbar(sm, ax=ax, shrink=0.5, pad=0.1, label="reasoning step")
    return _save(fig, path)


def plot_persistence_3d(dgms, path, title="Persistence diagram (3D)") -> Path:
    from ..topology.persistence import strip_infinite

    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")
    for k in range(len(dgms)):
        d = strip_infinite(dgms[k])
        if d.size:
            ax.scatter(d[:, 0], d[:, 1], np.full(len(d), k), s=16, alpha=0.75,
                       color=H_COLORS.get(k, "black"), label=f"H{k}")
    ax.set_xlabel("birth"); ax.set_ylabel("death"); ax.set_zlabel("homology dimension")
    ax.set_zticks(sorted(H_COLORS)[: len(dgms)])
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.view_init(elev=18, azim=-65)
    return _save(fig, path)


def plot_summary_surface(steps, series_labels, Z, path, title, zlabel) -> Path:
    """Z: (len(series_labels), len(steps)) surface over (series x reasoning step)."""
    fig = plt.figure(figsize=(8, 5.5))
    ax = fig.add_subplot(111, projection="3d")
    X, Y = np.meshgrid(np.asarray(steps, dtype=float), np.arange(len(series_labels), dtype=float))
    ax.plot_surface(X, Y, np.asarray(Z, dtype=float), cmap="plasma", alpha=0.92, edgecolor="none")
    ax.set_xlabel("reasoning step")
    ax.set_yticks(range(len(series_labels)))
    ax.set_yticklabels(series_labels)
    ax.set_zlabel(zlabel)
    ax.set_title(title)
    ax.view_init(elev=25, azim=-55)
    return _save(fig, path)
