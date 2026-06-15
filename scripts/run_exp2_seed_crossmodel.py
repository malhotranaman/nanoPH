#!/usr/bin/env python
"""Exp 2 CROSS-MODEL seed synthesis (LIGHT, no torch): every statistic vs its OWN permutation null.

Raw effect sizes are not comparable across models (e.g. the objective-separation U is 23.6 for Gemma but
0.74 for TinyLlama); the *standardized distance from each statistic's own permutation null* is. We put
both seed-replication findings on that single axis, for every model with >=2 dense seeds:

  * per-(seed, objective) early-shock concentration vs the checkpoint-ORDER null -> z_C
    (>0 = the burst beats time-shuffling; > 1.64 = one-sided p<.05). Nine dots per model, and the tight
    x-spread of the three seeds within an objective is the seed replication, made visual.
  * the objective-separation U vs the trajectory-permutation null -> z_U (one diamond per model;
    <= 0 = the three objectives reorganise *together* early, i.e. NOT separated beyond relabeling).

    uv run python scripts/run_exp2_seed_crossmodel.py

Writes results/figures/exp2_seeds/crossmodel_null_synthesis.png and results/metrics/exp2_seed_crossmodel.json
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from phlatent.analysis import cellstats as cs  # noqa: E402
from phlatent.viz import style as st  # noqa: E402

RES = Path("results")
RUNS = ["helpful", "harmless", "mixed"]
HOM = 1  # loops: the report's "H1 reorganises first"
P05_Z = 1.64   # one-sided normal threshold
NULL_Z = 1.96  # +/- band we shade as "indistinguishable from the null"
MODELS = [("exp2_gemma_dense", "Gemma-3-1B"),
          ("exp2_tinyllama_dense", "TinyLlama-1.1B"),
          ("exp2_mistral_dense", "Mistral-7B")]


def _seeds(base):
    return [(base, 0), (f"{base}_s1", 1), (f"{base}_s2", 2)]


def _headline(base, df):
    j = RES / "metrics" / f"{base}.json"
    if j.exists():
        m = json.loads(j.read_text())
        if "headline_layer" in m:
            return int(m["headline_layer"]), str(m["headline_condition"])
    layers = sorted(int(x) for x in df["layer"].unique())
    conds = list(df["condition"].unique())
    return (layers[-2] if len(layers) >= 2 else layers[-1]), ("harmful" if "harmful" in conds else conds[0])


def _diagram_seq(name, run, cond, layer):
    p = Path("activations/exp2") / name / "diagrams" / f"{run}.pkl"
    if not p.exists():
        return None
    with open(p, "rb") as f:
        cache = pickle.load(f)
    steps = sorted({k[0] for k in cache if k[1] == cond and k[2] == layer})
    return [cache[(s, cond, layer)]["full"] for s in steps]


def _z(obs, mean, std):
    return float((obs - mean) / std) if std and std > 0 else float("nan")


def compute_model(base):
    """Per model: z_U (objective separation vs its null) + per-(seed,objective) z_C (early shock)."""
    present = [(n, sd) for n, sd in _seeds(base) if (RES / "summaries" / f"{n}.parquet").exists()]
    if len(present) < 2:
        return None
    pooled = []
    for n, sd in present:
        c = cs.aggregate_cells(pd.read_parquet(RES / "summaries" / f"{n}.parquet"))
        c["seed"] = sd
        pooled.append(c)
    pooled = cs.standardize_cells(pd.concat(pooled, ignore_index=True))
    layer, cond = _headline(base, pooled)

    group_trajs = {}
    for run in RUNS:
        trajs = []
        for _, sd in present:
            _, M = cs.cell_trajectory(pooled[pooled.seed == sd], run, cond, layer)
            if M.shape[0] >= 3:
                trajs.append(M)
        if trajs:
            group_trajs[run] = trajs
    perm = cs.objective_separation_permutation(group_trajs, n_perm=5000, seed=0, return_null=True)
    nd = np.asarray(perm.get("null_dist", []), dtype=float)
    zU = _z(perm["U"], nd.mean(), nd.std()) if nd.size else float("nan")

    cells = []
    for n, sd in present:
        for run in RUNS:
            seq = _diagram_seq(n, run, cond, layer)
            if seq is None or len(seq) < 4:
                continue
            r = cs.checkpoint_order_null_diagrams(seq, HOM, n_shuffles=1000, seed=0)
            cells.append({"seed": sd, "run": run, "zC": _z(r["obs_concentration"], r["null_mean"], r["null_std"]),
                          "p": float(r["p"])})
    return {"layer": layer, "cond": cond, "n_seeds": len(present), "U": float(perm["U"]),
            "U_p": float(perm["p"]), "zU": zU, "cells": cells}


def main() -> None:
    st.use_style()
    results = [(b, d, compute_model(b)) for b, d in MODELS]
    results = [(b, d, r) for b, d, r in results if r is not None]
    if not results:
        print("[crossmodel] no model has >=2 dense seeds yet; aborting.")
        return
    print(f"[crossmodel] models: {[d for _, d, _ in results]}")

    n = len(results)
    ys = list(range(n))[::-1]                              # first model on top
    objoff = {"helpful": 0.20, "harmless": 0.0, "mixed": -0.20}
    allz = [c["zC"] for _, _, r in results for c in r["cells"]] + \
           [r["zU"] for _, _, r in results if np.isfinite(r["zU"])] + [0.0]
    xlo, xhi = min(allz) - 0.6, max(allz) + 0.8
    fig, ax = plt.subplots(figsize=(9.4, 1.55 * n + 1.4))
    ax.axvspan(P05_Z, xhi, color=st.NULL_GREY, alpha=0.13, zorder=0)    # significant zone (right of p<.05)
    ax.axvline(0.0, color="0.55", lw=1.0, zorder=1)                     # the null mean (z = 0)
    ax.axvline(P05_Z, color="0.3", ls="--", lw=1.1, zorder=1)           # one-sided p<.05

    ylabels = []
    for (_, d, r), y in zip(results, ys):
        for c in r["cells"]:                              # early-shock dots (seeds x objectives)
            ax.scatter(c["zC"], y + objoff[c["run"]], s=44, color=st.run_color(c["run"]),
                       edgecolors="white", linewidths=0.6, zorder=4)
        if np.isfinite(r["zU"]):                          # objective-separation U diamond
            ax.scatter(r["zU"], y, marker="D", s=92, color=st.INK, edgecolors="white",
                       linewidths=0.8, zorder=5)
            ax.annotate(f"$U$ (p={r['U_p']:.2f})", xy=(r["zU"], y), xytext=(0, 13),
                        textcoords="offset points", ha="center", fontsize=7.5, color=st.INK)
        ksig = sum(1 for c in r["cells"] if c["p"] < 0.05)
        ylabels.append(f"{d}\n({ksig}/{len(r['cells'])} cells p<.05)")

    ax.set_yticks(ys, ylabels)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlim(xlo, xhi)
    ax.set_xlabel(r"standardized distance from permutation null  ($\sigma$);  "
                  r"left of 0 = below null,  right of dashed = p$<$.05")
    ax.set_title("Seed replication across models: every statistic against its own null", fontsize=11.5)
    ax.text(P05_Z + 0.05, n - 0.43, "p$<$.05 (1-sided)", fontsize=7.5, color="0.3", va="top", ha="left")

    handles = [Line2D([0], [0], marker="o", ls="", mfc=st.run_color(rr), mec="white", ms=8, label=rr) for rr in RUNS]
    handles.append(Line2D([0], [0], marker="D", ls="", mfc=st.INK, mec="white", ms=8, label="objective $U$"))
    ax.legend(handles=handles, loc="center", fontsize=8, ncol=1, framealpha=0.92)

    out_png = RES / "figures" / "exp2_seeds" / "crossmodel_null_synthesis.png"
    st.save(fig, out_png)
    print(f"[crossmodel] -> {out_png}")

    dump = {b: {"display": d, "layer": r["layer"], "condition": r["cond"], "n_seeds": r["n_seeds"],
                "U": r["U"], "U_p": r["U_p"], "zU": r["zU"], "cells": r["cells"]}
            for b, d, r in results}
    (RES / "metrics" / "exp2_seed_crossmodel.json").write_text(json.dumps(dump, indent=2, default=str))
    print("[crossmodel] done")


if __name__ == "__main__":
    main()
