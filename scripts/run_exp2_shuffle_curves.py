"""Checkpoint-order shuffle demonstration: the early velocity peak vanishes when time is permuted.

This is the *visual* companion to the checkpoint-order permutation null (``shuffle_null.csv`` /
``fig:shufflenull``). For each dense model we build the full pairwise H1-Wasserstein matrix between
checkpoint diagrams once, read the observed consecutive-step velocity off its first off-diagonal (the
early burst), then draw many random checkpoint orders and recompute the velocity by matrix lookup. The
observed curve concentrates its movement early; the time-shuffled curves do not.

Pure analysis (numpy/scipy + persim via the topology module) over cached diagrams -- no torch.
Writes results/figures/exp2_cell/checkpoint_shuffle_curves.png and a small summary CSV.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from phlatent.analysis.cellstats import early_concentration
from phlatent.topology.distances import velocity
from phlatent.viz import style

DENSE = ["exp2_tinyllama_dense", "exp2_gemma_dense", "exp2_phi3_dense", "exp2_mistral_dense"]
DISPLAY = {"exp2_tinyllama_dense": "TinyLlama-1.1B", "exp2_gemma_dense": "Gemma-3-1B",
           "exp2_phi3_dense": "Phi-3-mini-3.8B", "exp2_mistral_dense": "Mistral-7B"}
RUN = "harmless"
COND = "harmful"
N_SHUFFLE = 1000
N_TRACE = 6
SEED = 0
FRAC = 1.0 / 3.0


def diagram_seq(name: str, run: str, cond: str, layer: int):
    """Sorted-by-step (steps, [H0,H1] diagrams) for one (run, cond, layer); mirrors the analysis script."""
    p = Path("activations/exp2") / name / "diagrams" / f"{run}.pkl"
    if not p.exists():
        return None, None
    with open(p, "rb") as f:
        cache = pickle.load(f)
    steps = sorted({k[0] for k in cache if k[1] == cond and k[2] == layer})
    return steps, [cache[(s, cond, layer)]["full"] for s in steps]


def pairwise_h1_wasserstein(seq) -> np.ndarray:
    """Full symmetric (T,T) H1-Wasserstein matrix; built once so every shuffle is a cheap lookup."""
    t = len(seq)
    w = np.zeros((t, t))
    for i in range(t):
        for j in range(i + 1, t):
            w[i, j] = w[j, i] = velocity(seq[i], seq[j], hom_deg=1)
    return w


def order_velocity(w: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Consecutive-step velocity for a given checkpoint order, by lookup into the distance matrix."""
    return w[order[:-1], order[1:]]


def main() -> None:
    style.use_style()
    nullcsv = Path("results/metrics/exp2_cell/shuffle_null.csv")
    annot = {}
    if nullcsv.exists():
        sdf = pd.read_csv(nullcsv)
        for _, r in sdf[(sdf["run"] == RUN) & (sdf["condition"] == COND)].iterrows():
            annot[r["model"]] = (float(r["obs_concentration"]), float(r["null_mean"]), float(r["p"]))

    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.2))
    rows = []
    for ax, name in zip(axes.ravel(), DENSE):
        # layer: read from the null csv if available, else fall back to the known headline layers.
        layer = {"exp2_tinyllama_dense": 17, "exp2_gemma_dense": 20,
                 "exp2_phi3_dense": 24, "exp2_mistral_dense": 24}[name]
        steps, seq = diagram_seq(name, RUN, COND, layer)
        if steps is None or seq is None or len(seq) < 3:
            ax.set_axis_off()
            ax.set_title(f"{DISPLAY[name]} (no diagrams)")
            continue
        w = pairwise_h1_wasserstein(seq)
        obs = order_velocity(w, np.arange(len(seq)))
        obs_share = obs / obs.sum()
        x = np.asarray(steps[1:], float)  # the checkpoint reached by each consecutive step

        shuf = np.empty((N_SHUFFLE, obs.size))
        shuf_conc = np.empty(N_SHUFFLE)
        for b in range(N_SHUFFLE):
            v = order_velocity(w, rng.permutation(len(seq)))
            shuf[b] = v / v.sum()
            shuf_conc[b] = early_concentration(v, FRAC)
        lo, mid, hi = np.percentile(shuf, [5, 50, 95], axis=0)

        # first-third "early" window the concentration statistic integrates over
        k = max(1, int(np.ceil(FRAC * obs.size)))
        ax.axvspan(x[0] - (x[1] - x[0]) * 0.5, x[k - 1] + (x[1] - x[0]) * 0.5,
                   color=style.ACCENT, alpha=0.06, lw=0, zorder=0)

        for b in range(N_TRACE):  # a few individual shuffled orders: peaks land anywhere
            ax.plot(x, shuf[b], color=style.NULL_GREY, alpha=0.30, lw=0.8, zorder=1)
        ax.fill_between(x, lo, hi, color=style.NULL_GREY, alpha=0.30, lw=0, zorder=1,
                        label="shuffled order (5--95\\%)")
        ax.plot(x, mid, color=style.NULL_GREY, ls="--", lw=1.6, zorder=2, label="shuffled median")
        ax.plot(x, obs_share, color=style.ACCENT, lw=2.4, marker="o", ms=4, zorder=3,
                label="observed order")

        oc, nm, p = annot.get(name, (early_concentration(obs, FRAC), float(shuf_conc.mean()), np.nan))
        ax.set_title(DISPLAY[name])
        ax.set_xlabel("training step")
        ax.set_ylabel("share of $H_1$ movement")
        ax.text(0.97, 0.93, f"$C_{{\\mathrm{{obs}}}}={oc:.2f}$\n$C_{{\\mathrm{{shuf}}}}={nm:.2f}$"
                            f"\n$p={p:.3f}$", transform=ax.transAxes, ha="right", va="top", fontsize=8)
        rows.append({"model": name, "obs_concentration": oc, "shuffled_mean": nm, "p": p,
                     "n_steps": int(obs.size)})

    h, l = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.005), fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = Path("results/figures/exp2_cell/checkpoint_shuffle_curves.png")
    style.save(fig, out)
    pd.DataFrame(rows).to_csv("results/metrics/exp2_cell/checkpoint_shuffle_curves.csv", index=False)
    print(f"[shuffle-curves] wrote {out} and CSV; per-model C: "
          + ", ".join(f"{DISPLAY[r['model']]}={r['obs_concentration']:.2f}/{r['shuffled_mean']:.2f}"
                      for r in rows))


if __name__ == "__main__":
    main()
