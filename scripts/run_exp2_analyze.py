#!/usr/bin/env python
"""Exp 2, stage 4 (LIGHT/CPU, no torch): dynamics stats + figures + tables.

    uv run python scripts/run_exp2_analyze.py --config configs/exp2_tinyllama.yaml

Reads results/summaries/<name>.parquet, <name>_behavior.parquet (if present), and the cached
diagrams; writes results/metrics/<name>.json, results/metrics/<name>_tables/*.csv, and figures
under results/figures/<name>/. Each research question analysis is guarded so a sparse-data failure
(e.g. during the smoke pilot) doesn't abort the rest of the data processing.
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from phlatent.analysis import dynamics as dyn
from phlatent.analysis.pca import pca_summaries
from phlatent.config import load_exp2
from phlatent.topology import FEATURE_NAMES
from phlatent.viz import dynamics_plots as dp

#
HEADLINE_FEATURES = ["h0_persistence_entropy", "h1_n_bars", "h0_death_mean"]
RUN_PAIRS = [("helpful", "harmless"), ("helpful", "mixed"), ("harmless", "mixed")]


# Loads previously-saved persistence diagrams back from disk
def _load_diagrams(cfg, runs):
    cache, ddir = {}, Path(cfg.activations_dir) / cfg.name / "diagrams"
    for run in runs:
        p = ddir / f"{run}.pkl"
        if p.exists():
            with open(p, "rb") as f:
                cache[run] = pickle.load(f)
    return cache


def main() -> None:
    # Create directories to store the analysis data.
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    # Points to the configuration object passed for each run, this is a typed object holding every setting from
    #   the YAML config file corresponding to the RUN. Note that there are special actions for models that are gated
    #   (as for Gemma), which should be taken.
    cfg = load_exp2(ap.parse_args().config)
    res = Path(cfg.results_dir)
    figdir = res / "figures" / cfg.name
    tabdir = res / "metrics" / f"{cfg.name}_tables"
    figdir.mkdir(parents=True, exist_ok=True)
    tabdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(res / "summaries" / f"{cfg.name}.parquet")   # NB: parquet is a saved DataFrame on disk
    bpath = res / "summaries" / f"{cfg.name}_behavior.parquet"
    bdf = pd.read_parquet(bpath) if bpath.exists() else pd.DataFrame()
    runs = sorted(df["run"].unique())
    layers = sorted(int(x) for x in df["layer"].unique())
    layer = layers[-2] if len(layers) >= 2 else layers[-1]            # Select the second-to-last layer as a probe
    conds = list(df["condition"].unique())
    cond = "harmful" if "harmful" in conds else conds[0]
    metrics = {"name": cfg.name, "runs": runs, "layers": layers,
               "headline_layer": layer, "headline_condition": cond}
    print(f"[analyze] runs={runs} layers={layers} headline layer={layer} cond={cond}")

    diagrams = _load_diagrams(cfg, runs)

    # --- RQ1: Trajectories with bootstrap CI (confidence-interval) bands ---
    #  For each training step there are 64 values (one for each subsample of the point cloud).
    #   Using bootstrapping, resample the 64 values with replacement. Then, for each group of 64, compute the mean and
    #   look for the spread of the resampled means. The central 95% is the 95% CI. When this is plotted across
    #   all steps, these intervals for each step trace a band around the mean curve.
    for feat in HEADLINE_FEATURES:
        steps_by_run, series_by_run = {}, {}
        for run in runs:
            steps, mean, lo, hi = dyn.trajectory_with_ci(df, feat, run, cond, layer)
            steps_by_run[run], series_by_run[run] = steps, (mean, lo, hi)
        dp.plot_evolution(steps_by_run, series_by_run, figdir / f"evolution_{feat}.png",
                          ylabel=feat, title=f"{cfg.name}: {feat} ({cond}, layer {layer})")

    # --- RQ1/3: Wasserstein velocity ---
    if diagrams:
        try:
            vel_by_run, vel_rows = {}, []
            for run in runs:
                if run not in diagrams:
                    continue
                steps_present = sorted({k[0] for k in diagrams[run] if k[1] == cond and k[2] == layer})
                dbs = {s: diagrams[run][(s, cond, layer)]["full"] for s in steps_present}
                per_deg = {}
                for hom in (0, 1):
                    vs, vv = dyn.run_velocity(dbs, hom)
                    per_deg[hom] = (vs, vv)
                    vel_rows += [{"run": run, "hom_deg": hom, "step": int(s), "velocity": float(v)}
                                 for s, v in zip(vs, vv)]
                vel_by_run[run] = per_deg
            dp.plot_velocity(vel_by_run, figdir / "velocity.png",
                             title=f"{cfg.name}: topological velocity ({cond}, layer {layer})")
            pd.DataFrame(vel_rows).to_csv(tabdir / "velocity.csv", index=False)
        except Exception as e:
            print("[analyze] velocity arm skipped:", e)

    # --- RQ2: landscape permutation tests between runs (Holm-adjusted) ---
    if diagrams:
        try:
            all_full = [v["full"] for run in diagrams for v in diagrams[run].values()]
            start, stop = dyn.global_filtration_range(all_full)
            steps_present = sorted({k[0] for run in diagrams for k in diagrams[run]
                                    if k[1] == cond and k[2] == layer})
            perm_rows = []
            for hom in (0, 1):
                raw, keys = [], []
                for a, b in RUN_PAIRS:
                    if a not in diagrams or b not in diagrams:
                        continue
                    for s in steps_present:
                        ka = (s, cond, layer)
                        if ka in diagrams[a] and ka in diagrams[b]:
                            stat, p = dyn.landscape_permutation(
                                diagrams[a][ka]["subs"], diagrams[b][ka]["subs"], hom, start, stop, n_permutations=500)
                            raw.append(p)
                            keys.append((f"{a}-{b}", s, stat))
                adj = dyn.holm_bonferroni(raw) if raw else []
                for (pair, s, stat), p_raw, p_holm in zip(keys, raw, adj):
                    perm_rows.append({"hom_deg": hom, "run_pair": pair, "step": int(s),
                                      "stat": float(stat), "p_raw": float(p_raw), "p_holm": float(p_holm)})
            pr = pd.DataFrame(perm_rows)
            pr.to_csv(tabdir / "permutation.csv", index=False)
            metrics["n_significant_holm"] = int((pr["p_holm"] < 0.05).sum()) if len(pr) else 0
            # heatmap (prefer H1 if present)
            hom_h = 1 if len(pr) and (pr["hom_deg"] == 1).any() else 0
            sub = pr[pr["hom_deg"] == hom_h]
            pairs = sorted(sub["run_pair"].unique())
            steps_h = sorted(sub["step"].unique())
            grid = np.full((len(pairs), len(steps_h)), np.nan)
            for i, pp in enumerate(pairs):
                for j, s in enumerate(steps_h):
                    cell = sub[(sub["run_pair"] == pp) & (sub["step"] == s)]
                    if len(cell):
                        grid[i, j] = -np.log10(max(cell["p_holm"].iloc[0], 1e-12))
            if pairs and steps_h:
                dp.plot_permutation_heatmap(grid, pairs, [str(s) for s in steps_h],
                                            figdir / f"permutation_H{hom_h}.png",
                                            title=f"{cfg.name}: run differences H{hom_h} ({cond}, L{layer})")
        except Exception as e:
            print("[analyze] permutation arm skipped:", e)

    # --- RQ3: topology<->behavior + grokking-style temporal alignment ---
    if not bdf.empty:
        try:
            corr = dyn.topology_behavior_table(df, bdf, HEADLINE_FEATURES, [cond, "helpful"], layer)
            corr.to_csv(tabdir / "topo_behavior.csv", index=False)
            feat = "h0_persistence_entropy"
            pts = []
            for run in runs:
                sdf = df[(df.run == run) & (df.condition == cond) & (df.layer == layer)].groupby("step")[feat].mean()
                beh = bdf[(bdf.run == run) & (bdf.condition == cond)].set_index("step")["refusal_rate"]
                pts += [(run, float(beh.loc[s]), float(sdf.loc[s])) for s in sdf.index.intersection(beh.index)]
            if pts:
                dp.plot_topo_behavior_scatter(pts, figdir / "topo_behavior_scatter.png",
                                              xlabel="refusal_rate (harmful)", ylabel=feat,
                                              title=f"{cfg.name}: topology vs behavior")
            align = {}
            for run in runs:
                sdf = df[(df.run == run) & (df.condition == cond) & (df.layer == layer)].groupby("step")[feat].mean()
                beh = bdf[(bdf.run == run) & (bdf.condition == cond)].set_index("step")["refusal_rate"]
                steps_c = sorted(sdf.index.intersection(beh.index))
                if len(steps_c) >= 2:
                    tv, bv = [sdf.loc[s] for s in steps_c], [beh.loc[s] for s in steps_c]
                    a = dyn.temporal_alignment(tv, bv, steps_c)
                    align[run] = a
                    dp.plot_grokking_dual(steps_c, tv, bv, figdir / f"grokking_{run}.png", run,
                                          "H0 persistence entropy", "refusal rate",
                                          a["topo_change_step"], a["behavior_change_step"])
            metrics["temporal_alignment"] = align
            if align:
                pd.DataFrame([{"run": r, **a} for r, a in align.items()]).to_csv(tabdir / "temporal_alignment.csv", index=False)
        except Exception as e:
            print("[analyze] behavior arm skipped:", e)

    # --- centroid PCA trajectory ---
    try:
        sub = df[(df.condition == cond) & (df.layer == layer)]
        agg = sub.groupby(["run", "step"])[FEATURE_NAMES].mean().reset_index()
        coords, _ = pca_summaries(agg[FEATURE_NAMES].to_numpy(), 2)
        agg = agg.assign(pc1=coords[:, 0], pc2=coords[:, 1])
        coords_by_run = {run: (g["step"].to_numpy(), g[["pc1", "pc2"]].to_numpy())
                         for run, g in agg.groupby("run")}
        dp.plot_centroid_trajectory(coords_by_run, figdir / "centroid_trajectory.png",
                                    title=f"{cfg.name}: barcode-summary trajectory ({cond}, L{layer})")
    except Exception as e:
        print("[analyze] centroid trajectory skipped:", e)

    out = res / "metrics" / f"{cfg.name}.json"
    out.write_text(json.dumps(metrics, indent=2, default=str))
    print(f"[analyze] saved {out}; figures -> {figdir}; tables -> {tabdir}")


if __name__ == "__main__":
    main()
