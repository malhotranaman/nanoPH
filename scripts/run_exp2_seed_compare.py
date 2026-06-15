#!/usr/bin/env python
"""Exp 2 SEED replication of the early shock + the POWERFUL objective-separation U-test (LIGHT, no torch).

Combines a model's 3 dense seed replicates (seed 0 = <base>, +<base>_s1, +<base>_s2). Defaults to Gemma;
pass --base/--display/--out/--metrics-name to run TinyLlama, Mistral, etc.
  * Early shock: the topological Wasserstein velocity (the metric the dense burst figures use) is
    overlaid across seeds per objective, and each (seed, objective) is tested against a checkpoint-ORDER
    null (reorder the checkpoints, recompute velocity; does the early concentration survive?). The
    per-(seed, objective) observed concentration, null distribution, and p are reported (grid figure + JSON).
  * Objective separation: with 3 replicate trajectories per objective the all-pairs statistic U is no
    longer relabel-invariant, so the trajectory-level permutation test is finally well-posed.

    uv run python scripts/run_exp2_seed_compare.py                                  # Gemma (default)
    uv run python scripts/run_exp2_seed_compare.py --base exp2_tinyllama_dense \\
        --display TinyLlama-1.1B --out exp2_tinyllama_seeds --metrics-name exp2_tinyllama_seed_Utest

Writes results/metrics/<metrics-name>.json and
results/figures/<out>/{seed_velocity_overlay,U_null_hist,seed_shock_nulls_grid}.png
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

from phlatent.analysis import cellstats as cs  # noqa: E402
from phlatent.analysis.dynamics import run_velocity  # noqa: E402
from phlatent.viz import style as st  # noqa: E402

RES = Path("results")
RUNS = ["helpful", "harmless", "mixed"]
HOM = 1  # loops: the report's "H1 reorganises first"


def _parse_args():
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default="exp2_gemma_dense",
                    help="seed-0 dense run name; seeds are <base>, <base>_s1, <base>_s2")
    ap.add_argument("--display", default="Gemma-3-1B", help="model name for the figure suptitle")
    ap.add_argument("--out", default="exp2_seeds", help="figure subdir under results/figures")
    ap.add_argument("--metrics-name", default="exp2_seed_Utest", help="json stem under results/metrics")
    return ap.parse_args()


def _derive(args):
    out = RES / "figures" / args.out
    seeds = [(args.base, 0), (f"{args.base}_s1", 1), (f"{args.base}_s2", 2)]
    return out, args.metrics_name, seeds


def _headline(name, df):
    j = RES / "metrics" / f"{name}.json"
    if j.exists():
        m = json.loads(j.read_text())
        if "headline_layer" in m:
            return int(m["headline_layer"]), str(m["headline_condition"])
    layers = sorted(int(x) for x in df["layer"].unique())
    conds = list(df["condition"].unique())
    return (layers[-2] if len(layers) >= 2 else layers[-1]), ("harmful" if "harmful" in conds else conds[0])


def _diagram_seq(name, run, cond, layer):
    """Sorted-by-step list of full [H0,H1] diagrams for one (run, cond, layer), and the steps."""
    p = Path("activations/exp2") / name / "diagrams" / f"{run}.pkl"
    if not p.exists():
        return None, None
    with open(p, "rb") as f:
        cache = pickle.load(f)
    steps = sorted({k[0] for k in cache if k[1] == cond and k[2] == layer})
    seq = [cache[(s, cond, layer)]["full"] for s in steps]
    return steps, seq


def main() -> None:
    args = _parse_args()
    out_dir, metrics_name, seeds = _derive(args)
    st.use_style()
    out_dir.mkdir(parents=True, exist_ok=True)
    present = [(n, sd) for n, sd in seeds if (RES / "summaries" / f"{n}.parquet").exists()]
    if len(present) < 2:
        print(f"[seeds] need >=2 seed parquets, found {len(present)}; aborting.")
        return
    print(f"[seeds] using {[n for n, _ in present]}")

    # --- objective separation: U-test on cell-mean trajectories pooled + standardized across seeds ---
    pooled = []
    for n, sd in present:
        c = cs.aggregate_cells(pd.read_parquet(RES / "summaries" / f"{n}.parquet"))
        c["seed"] = sd
        pooled.append(c)
    pooled = pd.concat(pooled, ignore_index=True)
    layer, cond = _headline(args.base, pooled)
    pooled = cs.standardize_cells(pooled)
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
    nulls = np.asarray(perm.pop("null_dist", []), dtype=float)
    print(f"[seeds] layer={layer} cond={cond}  U={perm['U']:.3g}  U-perm p={perm['p']}  n_rep={perm['n_rep']}")

    # --- early shock: Wasserstein velocity per (seed, run) + checkpoint-order null ---
    vel_by = {}            # (run, sd) -> (steps[1:], velocity)
    null_by = {}           # (run, sd) -> full checkpoint-order null distribution (per-cell grid figure)
    seed_nulls = []
    for n, sd in present:
        for run in RUNS:
            steps, seq = _diagram_seq(n, run, cond, layer)
            if seq is None or steps is None or len(seq) < 4:
                continue
            dbs = {s: d for s, d in zip(steps, seq)}
            vs, vv = run_velocity(dbs, HOM)
            vel_by[(run, sd)] = (vs, vv)
            r = cs.checkpoint_order_null_diagrams(seq, HOM, n_shuffles=1000, seed=0, return_null=True)
            null_by[(run, sd)] = np.asarray(r["null_dist"], dtype=float)
            seed_nulls.append({"run": run, "seed": sd, "hom": HOM, "obs_concentration": r["obs_concentration"],
                               "null_mean": r["null_mean"], "null_std": r["null_std"], "null_p95": r["null_p95"],
                               "p": r["p"], "peak_fraction": r["peak_fraction"]})
    n_sig = sum(1 for r in seed_nulls if r["p"] < 0.05)
    above = sum(1 for r in seed_nulls if r["obs_concentration"] > r["null_mean"])
    print(f"[seeds] per-seed H{HOM} early-shock null: {n_sig}/{len(seed_nulls)} sig (p<0.05); "
          f"{above}/{len(seed_nulls)} above null")

    out = {"layer": layer, "condition": cond, "n_seeds": len(present), "hom": HOM,
           "U": perm["U"], "U_perm_p": perm["p"], "degenerate": perm["degenerate"], "n_rep": perm["n_rep"],
           "U_null_mean": perm.get("null_mean"), "n_perm": perm["n_perm"],
           "shock_n_sig_p05": n_sig, "shock_n_above_null": above, "shock_total": len(seed_nulls),
           "seed_shuffle_nulls": seed_nulls}
    (RES / "metrics" / f"{metrics_name}.json").write_text(json.dumps(out, indent=2, default=str))

    # --- figure 1: Wasserstein-velocity burst across seeds, per objective (mean + spread band) ---
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), sharey=True)
    for k, (ax, run) in enumerate(zip(axes, RUNS)):
        curves = []
        for ci, (_, sd) in enumerate(present):
            if (run, sd) in vel_by:
                vs, vv = vel_by[(run, sd)]
                if len(vv) and np.max(vv) > 0:
                    nv = vv / np.max(vv)
                    ax.plot(vs, nv, "-", lw=1.0, alpha=0.5, color=st.OKABE_ITO[ci], label=f"seed {sd}")
                    curves.append((np.asarray(vs), nv))
        if curves:
            Tmin = min(len(c[1]) for c in curves)        # align band on the shared early window across seeds
            steps0 = np.asarray(curves[0][0])[:Tmin]
            Y = np.vstack([c[1][:Tmin] for c in curves])
            if Y.shape[0]:
                m = Y.mean(0)
                ax.fill_between(steps0, Y.min(0), Y.max(0), color=st.run_color(run), alpha=0.15, zorder=1)
                ax.plot(steps0, m, "-o", ms=4, lw=2.4, color=st.run_color(run), label="mean", zorder=3)
                kpk = int(np.argmax(m))
                # offset the label below the top title band, on the open side of the peak, so it never
                # overlaps the left-aligned panel title (early-peaking bursts sit under it otherwise).
                side = steps0[kpk] > 0.55 * steps0[-1]
                ax.annotate("burst", xy=(steps0[kpk], m[kpk]), xytext=(-14 if side else 14, -12),
                            textcoords="offset points", ha="right" if side else "left", va="top",
                            fontsize=8, arrowprops=dict(arrowstyle="->", color="0.3", lw=1.0))
        ax.set_title(run, color=st.run_color(run), fontsize=10); ax.set_xlabel("training step")
        st.panel_label(ax, "abc"[k])
    axes[0].set_ylabel(f"$H_{HOM}$ velocity / max"); axes[0].legend(loc="upper right", fontsize=7.5)
    fig.suptitle(f"Early topological shock replicates across seeds ({args.display})", fontsize=11)
    st.save(fig, out_dir / "seed_velocity_overlay.png")
    print(f"[seeds] -> {out_dir/'seed_velocity_overlay.png'}")

    # --- figure 2: observed U vs the trajectory-permutation null ---
    if nulls.size:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(nulls, bins=42, color=st.NULL_GREY, alpha=0.9, label="permuted-label null")
        ax.axvspan(perm["U"], max(float(nulls.max()), perm["U"]) * 1.02, color=st.ACCENT, alpha=0.08)
        ax.axvline(perm["U"], color=st.ACCENT, lw=2.4, label=f"observed $U$  ($p={perm['p']:.3g}$)")
        ax.set_xlabel("objective-separation statistic $U$"); ax.set_ylabel("count")
        ax.set_title(f"Trajectory-permutation test ({len(present)} seeds, {perm['n_perm']} perms)", fontsize=10.5)
        ax.legend(fontsize=8)
        st.save(fig, out_dir / "U_null_hist.png")
        print(f"[seeds] -> {out_dir/'U_null_hist.png'}")

    # --- figure 3: per-(seed, objective) checkpoint-order null distributions (concentration + p) ---
    if null_by:
        info = {(d["run"], d["seed"]): d for d in seed_nulls}
        seeds_present = [sd for _, sd in present]
        nrow, ncol = len(seeds_present), len(RUNS)
        fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.45 * nrow), squeeze=False, sharex=True)
        for i, sd in enumerate(seeds_present):
            for j, run in enumerate(RUNS):
                ax = axes[i][j]
                if (run, sd) not in null_by:
                    ax.axis("off")
                    continue
                nd, d = null_by[(run, sd)], info[(run, sd)]
                ax.hist(nd, bins=30, color=st.NULL_GREY, alpha=0.9)
                ax.axvline(d["obs_concentration"], color=st.ACCENT, lw=2.0)
                ax.set_title(f"seed {sd} · {run}", color=st.run_color(run), fontsize=9)
                ax.annotate(f"$C$={d['obs_concentration']:.2f}\n$p$={d['p']:.3g}",
                            xy=(0.96, 0.94), xycoords="axes fraction", ha="right", va="top", fontsize=7.5)
                if i == nrow - 1:
                    ax.set_xlabel("early concentration")
                if j == 0:
                    ax.set_ylabel("count")
        fig.suptitle(f"Early-shock checkpoint-order null per seed $\\times$ objective "
                     f"($H_{HOM}$, {args.display})", fontsize=11)
        st.save(fig, out_dir / "seed_shock_nulls_grid.png")
        print(f"[seeds] -> {out_dir/'seed_shock_nulls_grid.png'}")
    print("[seeds] done")


if __name__ == "__main__":
    main()
