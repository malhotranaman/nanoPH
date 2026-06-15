"""Shared publication style for the figures. Pure matplotlib (no torch, no heavy deps).

A single ``use_style()`` sets a clean, consistent look (despined axes, subtle grid, left-aligned bold
titles, constrained layout, high DPI); the palettes and small helpers (panel letters, raincloud, a
diverging norm centred at zero) keep every figure on the same visual language. Colours for the three
fine-tuning objectives match the rest of the project (ColorBrewer Dark2, colour-blind safe).
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from cycler import cycler
from matplotlib.colors import TwoSlopeNorm

# --- palettes --------------------------------------------------------------------------------------
# Objectives (consistent with viz/dynamics_plots.RUN_COLORS); Dark2 -> colour-blind safe.
RUN_COLORS = {"helpful": "#1b9e77", "harmless": "#d95f02", "mixed": "#7570b3"}
# Okabe-Ito categorical (for seeds / models / extra series).
OKABE_ITO = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#F0E442", "#000000"]
INK = "#222222"          # near-black for the "behaviour"/reference series and text accents
NULL_GREY = "#b8b8b8"    # permutation / shuffled null
ACCENT = "#d1495b"       # single warm accent for observed values / callouts
try:                     # Crameri perceptually-uniform, CVD-safe maps (the TDA gold standard)
    import cmcrameri.cm as _cmc  # type: ignore[import]
    DIVERGING, SEQUENTIAL = _cmc.vik, _cmc.batlow
except Exception:        # graceful fallback to matplotlib built-ins
    DIVERGING, SEQUENTIAL = plt.get_cmap("RdBu_r"), plt.get_cmap("viridis")


def use_style() -> None:
    """Apply the publication rcParams. Call once at the top of a figure script."""
    mpl.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 220, "savefig.bbox": "tight",
        "figure.constrained_layout.use": True,
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8.5,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.9, "axes.edgecolor": "#444444", "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": "#444444", "ytick.color": "#444444",
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#9aa0a6",
        "grid.alpha": 0.22, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "lines.linewidth": 1.9, "lines.markersize": 5, "lines.solid_capstyle": "round",
        "legend.frameon": False, "legend.handlelength": 1.6, "legend.columnspacing": 1.2,
        "patch.linewidth": 0.0,
        "axes.prop_cycle": cycler(color=OKABE_ITO),
    })


def run_color(run: str) -> str:
    return RUN_COLORS.get(run, "#555555")


def panel_label(ax, letter: str, dx: float = -0.02, dy: float = 1.04) -> None:
    """Bold (a)/(b)/... label in axes-fraction coords, top-left."""
    ax.text(dx, dy, f"({letter})", transform=ax.transAxes, fontsize=12, fontweight="bold",
            va="bottom", ha="right", color=INK)


def diverging_norm(values, vmax: float | None = None):
    """A 0-centred normaliser for a diverging map (so +/- read symmetrically)."""
    v = float(vmax) if vmax is not None else float(np.nanmax(np.abs(values)) or 1.0)
    return TwoSlopeNorm(vmin=-v, vcenter=0.0, vmax=v)


def raincloud(ax, data, pos: float, color: str, width: float = 0.32, *, orient: str = "h",
              seed: int = 0) -> None:
    """A compact raincloud (half-violin + jittered strip) at ``pos``.

    ``orient='h'`` lays clouds along the y-axis (one row per category). Pure matplotlib so it stays a
    light dependency; the boxless half-violin + strip reads cleanly for a permutation null.
    """
    data = np.asarray(data, dtype=float)
    data = data[np.isfinite(data)]
    if data.size == 0:
        return
    rng = np.random.default_rng(seed)
    try:
        parts = ax.violinplot([data], positions=[pos], widths=width * 1.8, vert=(orient == "v"),
                              showextrema=False, showmeans=False, showmedians=False)
        for b in parts["bodies"]:
            verts = b.get_paths()[0].vertices
            if orient == "h":                      # keep only the upper half -> a "cloud"
                verts[:, 1] = np.clip(verts[:, 1], pos, None)
            else:
                verts[:, 0] = np.clip(verts[:, 0], pos, None)
            b.set_facecolor(color); b.set_alpha(0.30); b.set_edgecolor("none")
    except Exception:
        pass
    jit = pos - 0.10 - rng.uniform(0, 0.06, size=data.size)   # strip just below the cloud
    if orient == "h":
        ax.scatter(data, jit, s=6, color=color, alpha=0.45, edgecolors="none", zorder=3)
    else:
        ax.scatter(jit, data, s=6, color=color, alpha=0.45, edgecolors="none", zorder=3)


def save(fig, path) -> None:
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
