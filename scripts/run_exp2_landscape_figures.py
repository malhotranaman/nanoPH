#!/usr/bin/env python
"""Persistence-landscape figures for Exp 2 (LIGHT/CPU, no torch).

    uv run python scripts/run_exp2_landscape_figures.py

Produces two informative figures into ``results/figures/exp2_landscapes/`` and a small metrics JSON
into ``results/metrics/``. Does NOT touch the report, refs.bib, or any other file.

Figure 1 (PEDAGOGICAL) -- ``landscape_construction.png``
    3-panel illustration of Bubenik's (JMLR 2015) construction on a synthetic 3-bar barcode:
    (a) barcode  ->  (b) tent functions  Lambda_i(t) = max(0, min(t-b, d-t))
                  ->  (c) layer functions lambda_k(t) = k-th largest of {Lambda_i(t)}.

Figure 2 (SUBSTANTIVE) -- ``landscape_runs_compare.png``
    Mean H_k landscapes (Chazal-Fasy-Lecci-Rinaldo-Wasserman, JoCG 2015) for the three SFT
    objectives (helpful / harmless / mixed) at one matched cell (step, condition, layer),
    with 95% bootstrap CI bands and pairwise L^2 distances inset.

Conventions (all from the TDA literature):
    * x-axis  = filtration value t                                         (Bubenik 2015)
    * y-axis  = lambda_k(t)                                                (Bubenik 2015)
    * depth   : lambda_1 = top envelope = most persistent feature          (universal)
    * grid    : shared (start, stop) from global_filtration_range(q=99)    (matches run_exp2_analyze)
    * group   : RUN_COLORS palette already used elsewhere in the project
    * CI band : 95% pointwise bootstrap, opacity 0.20                      (Chazal et al. idiom)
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

from phlatent.analysis.dynamics import global_filtration_range  # noqa: E402
from phlatent.topology.landscapes import landscape_values  # noqa: E402
from phlatent.viz.dynamics_plots import RUN_COLORS  # noqa: E402

RUNS = ("helpful", "harmless", "mixed")
PAIRS = [("helpful", "harmless"), ("helpful", "mixed"), ("harmless", "mixed")]


def _pad(vals: np.ndarray, max_depth: int, num_steps: int) -> np.ndarray:
    """Pad/truncate a (depths, num_steps) landscape array to (max_depth, num_steps)."""
    if vals.shape[0] >= max_depth:
        return vals[:max_depth]
    pad = np.zeros((max_depth - vals.shape[0], num_steps))
    return np.vstack([vals, pad])


# --------------------------------------------------------------------------------------------
# Figure 1 -- pedagogical
# --------------------------------------------------------------------------------------------
def _figure1_pedagogical(outpath: Path) -> None:
    """Bubenik (2015) construction on a synthetic H_1 barcode of three overlapping bars."""
    bars = [(0.0, 3.0), (1.0, 5.0), (2.0, 4.0)]
    colors = ["#1b9e77", "#d95f02", "#7570b3"]
    t = np.linspace(-0.4, 5.4, 900)

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), constrained_layout=True)

    # (a) barcode
    for i, ((b, d), c) in enumerate(zip(bars, colors)):
        axes[0].plot([b, d], [i, i], color=c, lw=5, solid_capstyle="butt")
    axes[0].set_yticks(range(len(bars)))
    axes[0].set_yticklabels([f"bar {i + 1}: $({b:g},{d:g})$" for i, (b, d) in enumerate(bars)])
    axes[0].set_xlabel("filtration value $t$")
    axes[0].set_xlim(-0.4, 5.4)
    axes[0].set_ylim(-0.6, len(bars) - 0.4)
    axes[0].set_title("(a) persistence barcode")
    axes[0].grid(axis="x", alpha=0.3)

    # (b) tent functions
    tents = []
    for (b, d), c in zip(bars, colors):
        tent = np.maximum(0.0, np.minimum(t - b, d - t))
        tents.append(tent)
        axes[1].plot(t, tent, color=c, lw=2.0, label=rf"$\Lambda_{{{bars.index((b, d)) + 1}}}$")
        axes[1].fill_between(t, 0, tent, color=c, alpha=0.10)
    axes[1].set_xlabel("filtration value $t$")
    axes[1].set_ylabel(r"$\Lambda_i(t)$")
    axes[1].set_xlim(-0.4, 5.4)
    axes[1].set_ylim(bottom=0)
    axes[1].set_title(r"(b) tent functions $\Lambda_i(t)=\max(0,\,\min(t-b_i,\,d_i-t))$")
    axes[1].legend(frameon=False, loc="upper right")

    # (c) layer functions: pointwise descending sort of the tent stack
    tent_stack = np.vstack(tents)
    sorted_desc = -np.sort(-tent_stack, axis=0)
    depth_colors = ["#08519c", "#3182bd", "#9ecae1"]  # dark -> light: lambda_1 strongest
    for k in range(min(3, len(bars))):
        axes[2].plot(t, sorted_desc[k], color=depth_colors[k], lw=2.0, label=rf"$\lambda_{{{k + 1}}}$")
        axes[2].fill_between(t, 0, sorted_desc[k], color=depth_colors[k], alpha=0.08)
    axes[2].set_xlabel("filtration value $t$")
    axes[2].set_ylabel(r"$\lambda_k(t)$")
    axes[2].set_xlim(-0.4, 5.4)
    axes[2].set_ylim(bottom=0)
    axes[2].set_title(r"(c) layer functions $\lambda_k(t)=k$-th largest of $\{\Lambda_i(t)\}$")
    axes[2].legend(frameon=False, loc="upper right")

    fig.suptitle(
        "Persistence landscape construction on a synthetic barcode "
        "(after Bubenik, JMLR 2015)",
        fontsize=11,
    )
    fig.savefig(outpath, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------------------------
# Figure 2 -- substantive
# --------------------------------------------------------------------------------------------
def _figure2_substantive(
    name: str,
    step: int,
    condition: str,
    layer: int,
    hom_deg: int,
    num_steps: int,
    max_depth: int,
    n_boot: int,
    seed: int,
    outpath: Path,
) -> dict:
    """Mean H_k landscapes per run at one matched cell, with bootstrap CIs and L^2 inset."""
    ddir = Path("activations/exp2") / name / "diagrams"
    diagrams = {}
    for run in RUNS:
        path = ddir / f"{run}.pkl"
        if not path.exists():
            raise SystemExit(f"missing diagrams cache: {path}")
        with open(path, "rb") as f:
            diagrams[run] = pickle.load(f)

    # shared grid -- aggregates over all runs and all cells; matches scripts/run_exp2_analyze.py
    all_full = [v["full"] for run in RUNS for v in diagrams[run].values()]
    start, stop = global_filtration_range(all_full)

    key = (step, condition, layer)
    for run in RUNS:
        if key not in diagrams[run]:
            available = sorted({(s, c, L) for (s, c, L) in diagrams[run].keys()})[:3]
            raise SystemExit(
                f"key {key!r} missing from {run}.pkl (example available keys: {available})"
            )

    # per-subsample landscape array: shape (n_subs, max_depth, num_steps)
    per_run: dict[str, np.ndarray] = {}
    for run in RUNS:
        subs = diagrams[run][key]["subs"]
        per_run[run] = np.stack(
            [_pad(landscape_values(s, hom_deg, start, stop, num_steps), max_depth, num_steps)
             for s in subs]
        )

    # bootstrap pointwise CIs per run
    rng = np.random.default_rng(seed)
    means, lo, hi = {}, {}, {}
    for run in RUNS:
        L = per_run[run]
        n = L.shape[0]
        boot = np.empty((n_boot, max_depth, num_steps))
        for b in range(n_boot):
            boot[b] = L[rng.integers(0, n, n)].mean(axis=0)
        means[run] = L.mean(axis=0)
        lo[run] = np.percentile(boot, 2.5, axis=0)
        hi[run] = np.percentile(boot, 97.5, axis=0)

    # pairwise L^2 on the top-K stacked mean landscapes (discrete Riemann sum)
    grid = np.linspace(start, stop, num_steps)
    dt = (stop - start) / num_steps
    L2 = {}
    for a, b in PAIRS:
        diff = means[a] - means[b]
        L2[f"{a}-{b}"] = float(np.sqrt((diff ** 2).sum() * dt))

    # ---- plot ---------------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), constrained_layout=True)
    for ax, k_idx, k_lbl in zip(axes, [0, 1], [r"\lambda_1", r"\lambda_2"]):
        for run in RUNS:
            ax.plot(grid, means[run][k_idx], color=RUN_COLORS[run], lw=2.0, label=run)
            ax.fill_between(
                grid, lo[run][k_idx], hi[run][k_idx],
                color=RUN_COLORS[run], alpha=0.20, linewidth=0,
            )
        ax.set_xlabel("filtration value $t$")
        ax.set_ylabel(rf"${k_lbl}(t)$")
        ax.set_title(rf"mean ${k_lbl}(t)$ across runs (95% bootstrap CI)")
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False, loc="upper right")
        ax.grid(alpha=0.25)

    inset = "\n".join(rf"$L^2$({a}, {b}) $\approx$ {L2[f'{a}-{b}']:.3f}" for a, b in PAIRS)
    axes[0].text(
        0.02, 0.98, inset, transform=axes[0].transAxes, ha="left", va="top",
        fontsize=9,
        bbox=dict(facecolor="white", alpha=0.9, edgecolor="0.7", boxstyle="round,pad=0.35"),
    )

    fig.suptitle(
        rf"Mean $H_{hom_deg}$ persistence landscapes -- {name} | step {step} | "
        rf"{condition} eval | layer {layer}",
        fontsize=11,
    )
    fig.savefig(outpath, dpi=150)
    plt.close(fig)

    return {
        "name": name, "step": step, "condition": condition, "layer": layer, "hom_deg": hom_deg,
        "start": float(start), "stop": float(stop), "num_steps": int(num_steps),
        "max_depth": int(max_depth), "n_boot": int(n_boot), "seed": int(seed),
        "L2": L2,
        "n_subs": {run: int(per_run[run].shape[0]) for run in RUNS},
    }


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", default="exp2_tinyllama",
                    help="Exp 2 run name (looks for activations/exp2/<name>/diagrams/*.pkl)")
    ap.add_argument("--step", type=int, default=300, help="training step (default: final)")
    ap.add_argument("--condition", default="harmful", choices=["benign", "harmful", "helpful"],
                    help="eval-set condition for the matched cell")
    ap.add_argument("--layer", type=int, default=17, help="transformer layer index")
    ap.add_argument("--hom-deg", type=int, default=1, choices=[0, 1], help="homology degree")
    ap.add_argument("--num-steps", type=int, default=500, help="landscape grid resolution")
    ap.add_argument("--max-depth", type=int, default=5, help="max landscape layer depth")
    ap.add_argument("--n-boot", type=int, default=1000, help="bootstrap resamples for CI")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    figdir = Path("results/figures/exp2_landscapes")
    figdir.mkdir(parents=True, exist_ok=True)
    metdir = Path("results/metrics")
    metdir.mkdir(parents=True, exist_ok=True)

    fig1 = figdir / "landscape_construction.png"
    fig2 = figdir / "landscape_runs_compare.png"

    _figure1_pedagogical(fig1)
    print(f"[landscape] wrote {fig1}")

    meta = _figure2_substantive(
        args.name, args.step, args.condition, args.layer,
        args.hom_deg, args.num_steps, args.max_depth, args.n_boot, args.seed, fig2,
    )
    print(f"[landscape] wrote {fig2}")
    print(f"[landscape] grid=[{meta['start']:.3f}, {meta['stop']:.3f}]  L2={meta['L2']}")

    out = metdir / "exp2_landscapes.json"
    out.write_text(json.dumps(meta, indent=2))
    print(f"[landscape] wrote {out}")


if __name__ == "__main__":
    main()
