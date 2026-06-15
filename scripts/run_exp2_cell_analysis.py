#!/usr/bin/env python
"""Exp 2 CELL-LEVEL (de-pseudoreplicated) analysis (LIGHT/CPU, no torch).

The conservative companion to the subsample-level analysis: collapse each cell's 64 overlapping
subsamples to one mean vector z-bar, then do inference at the cell/trajectory level, leading with
EFFECT SIZES (with bootstrap CIs) rather than p-values. Runs entirely off the already-saved
summaries parquets -- no recompute. Produces, under results/metrics/exp2_cell/:

  <name>_objective_separation.json  : U + (single-seed, degenerate-flagged) permutation; per run-pair
                                      cell-level energy distance (+CI) and the OVER-POWERED subsample
                                      permutation p at the final checkpoint (the de-bias contrast).
  effect_sizes_long.csv             : per (model, pair, feature) cell-level Hedges g (+CI) for forest plots.
  directions_cosines.csv            : pairwise cosine of objective displacement directions (mean trajectory).
  <dense>_shuffle_null.csv          : checkpoint-ORDER permutation null for the early-shock burst.
  gaussian_floor.csv                : 41-vector on isotropic Gaussian clouds (structureless reference).
  exp2_cell_summary.json            : roll-up.

    uv run python scripts/run_exp2_cell_analysis.py
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from phlatent.analysis import cellstats as cs
from phlatent.analysis.stats import (
    bootstrap_effect_ci,
    energy_distance,
    hedges_g,
    permutation_test,
)
from phlatent.topology import FEATURE_NAMES

COARSE = ["exp2_tinyllama", "exp2_gemma", "exp2_phi3", "exp2_mistral"]
DENSE = ["exp2_tinyllama_dense", "exp2_gemma_dense", "exp2_phi3_dense", "exp2_mistral_dense"]
RUN_PAIRS = [("helpful", "harmless"), ("helpful", "mixed"), ("harmless", "mixed")]
# hidden sizes (for the isotropic Gaussian floor only; the matched-moment floor comes from the heavy pass)
MODEL_DIM = {"tinyllama": 2048, "gemma": 1152, "phi3": 3072, "mistral": 4096}
RES = Path("results")
OUT = RES / "metrics" / "exp2_cell"


def _load(name: str):
    p = RES / "summaries" / f"{name}.parquet"
    return pd.read_parquet(p) if p.exists() else None


def _headline(name: str, df: pd.DataFrame):
    """(layer, condition): prefer the metrics JSON the per-model analyze step wrote, else fall back."""
    j = RES / "metrics" / f"{name}.json"
    if j.exists():
        m = json.loads(j.read_text())
        if "headline_layer" in m and "headline_condition" in m:
            return int(m["headline_layer"]), str(m["headline_condition"])
    layers = sorted(int(x) for x in df["layer"].unique())
    conds = list(df["condition"].unique())
    return (layers[-2] if len(layers) >= 2 else layers[-1]), ("harmful" if "harmful" in conds else conds[0])


def _model_key(name: str) -> str:
    for k in MODEL_DIM:
        if k in name:
            return k
    return "tinyllama"


def _standardize(cells: pd.DataFrame) -> pd.DataFrame:
    return cs.standardize_cells(cells)


def objective_separation(name: str, df: pd.DataFrame):
    cells = _standardize(cs.aggregate_cells(df))
    layer, cond = _headline(name, df)
    runs = [r for r in ("helpful", "harmless", "mixed") if r in set(df["run"])]
    gt = cs.group_trajectories(cells, cond, layer, runs=runs)
    perm = cs.objective_separation_permutation(gt, n_perm=2000, seed=0)
    final = int(max(df["step"]))
    pairs = {}
    for a, b in RUN_PAIRS:
        if a not in gt or b not in gt:
            continue
        ed, lo, hi = bootstrap_effect_ci(gt[a], gt[b], fn=energy_distance, n_boot=1000, seed=0)
        # the OVER-POWERED subsample test at the final checkpoint (64 vs 64), for the de-bias contrast
        ma = (df.run == a) & (df.step == final) & (df.condition == cond) & (df.layer == layer)
        mb = (df.run == b) & (df.step == final) & (df.condition == cond) & (df.layer == layer)
        sa = np.asarray(df[ma][FEATURE_NAMES], dtype=float)
        sb = np.asarray(df[mb][FEATURE_NAMES], dtype=float)
        _, sub_p = permutation_test(sa, sb, n_permutations=1000, seed=0) if len(sa) and len(sb) else (0.0, float("nan"))
        pairs[f"{a}-{b}"] = {"cell_energy_distance": ed, "energy_ci": [lo, hi],
                             "subsample_perm_p_final": float(sub_p), "n_cells_per_obj": int(gt[a].shape[0])}
    return {"name": name, "layer": layer, "condition": cond, "U": perm["U"], "U_perm_p": perm["p"],
            "U_degenerate": perm["degenerate"], "n_rep": perm["n_rep"], "pairs": pairs}, cells, gt, (layer, cond)


def per_feature_effects(name: str, gt: dict) -> list[dict]:
    """Cell-level Hedges g per feature over checkpoints, for each run pair (forest-plot rows)."""
    rows = []
    for a, b in RUN_PAIRS:
        if a not in gt or b not in gt:
            continue
        for i, feat in enumerate(FEATURE_NAMES):
            g, lo, hi = bootstrap_effect_ci(gt[a][:, i], gt[b][:, i], fn=hedges_g, n_boot=500, seed=0)
            rows.append({"model": name, "pair": f"{a}-{b}", "feature": feat,
                         "hedges_g": g, "g_lo": lo, "g_hi": hi})
    return rows


def directions(name: str, gt: dict) -> list[dict]:
    if len(gt) < 2:
        return []
    labels, C = cs.direction_cosines(cs.displacement_directions(gt))
    rows = []
    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            rows.append({"model": name, "obj_a": labels[i], "obj_b": labels[j], "cosine": float(C[i, j])})
    return rows


def _diagram_seq(name, run, cond, layer):
    """Sorted-by-step list of full [H0,H1] diagrams for one (run, cond, layer)."""
    p = Path("activations/exp2") / name / "diagrams" / f"{run}.pkl"
    if not p.exists():
        return None, None
    with open(p, "rb") as f:
        cache = pickle.load(f)
    steps = sorted({k[0] for k in cache if k[1] == cond and k[2] == layer})
    return steps, [cache[(s, cond, layer)]["full"] for s in steps]


def shuffle_null(name: str, df: pd.DataFrame):
    """Checkpoint-order null on the H1 Wasserstein velocity (the faithful early-shock metric).

    Returns ``(rows, null_dists)``; ``null_dists`` maps ``"<name>__<run>"`` to the null sample array so
    the figure can draw the full permutation distribution (the academic permutation-test view).
    """
    layer, cond = _headline(name, df)
    rows, null_dists = [], {}
    for run in [r for r in ("helpful", "harmless", "mixed") if r in set(df["run"])]:
        _, seq = _diagram_seq(name, run, cond, layer)
        if seq is None or len(seq) < 4:
            continue
        r = cs.checkpoint_order_null_diagrams(seq, hom_deg=1, n_shuffles=2000, seed=0, return_null=True)
        rows.append({"model": name, "run": run, "layer": layer, "condition": cond, "hom": 1,
                     "obs_concentration": r["obs_concentration"], "null_mean": r["null_mean"],
                     "null_std": r["null_std"], "null_p95": r["null_p95"],
                     "p": r["p"], "peak_fraction": r["peak_fraction"]})
        null_dists[f"{name}__{run}"] = r["null_dist"]
    return rows, null_dists


def gaussian_floor(dim: int, n: int = 250, size: int = 160, B: int = 64, seed: int = 0) -> np.ndarray:
    """Mean 41-vector over B subsamples of an isotropic N(0,I_dim) cloud -- a structureless reference."""
    from phlatent.sampling import subsample_clouds
    from phlatent.topology import barcode_summary, compute_vr
    cloud = np.random.default_rng(seed).standard_normal((n, dim))
    vecs = [barcode_summary(compute_vr(c, metric="euclidean", maxdim=1))
            for c in subsample_clouds(cloud, size, B, seed=seed)]
    return np.mean(vecs, axis=0)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--names", nargs="+", default=COARSE)
    ap.add_argument("--dense-names", nargs="+", default=DENSE)
    ap.add_argument("--skip-floor", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    summary: dict = {"models": {}}
    eff_rows, dir_rows = [], []
    for name in args.names:
        df = _load(name)
        if df is None:
            print(f"[cell] skip {name} (no summaries)")
            continue
        sep, _, gt, _ = objective_separation(name, df)
        (OUT / f"{name}_objective_separation.json").write_text(json.dumps(sep, indent=2, default=str))
        eff_rows += per_feature_effects(name, gt)
        dir_rows += directions(name, gt)
        summary["models"][name] = {"U": sep["U"], "U_perm_p": sep["U_perm_p"],
                                   "U_degenerate": sep["U_degenerate"], "layer": sep["layer"],
                                   "condition": sep["condition"],
                                   "pairs": {k: {"energy": v["cell_energy_distance"],
                                                 "subsample_p": v["subsample_perm_p_final"]}
                                             for k, v in sep["pairs"].items()}}
        print(f"[cell] {name}: U={sep['U']:.3g} U_p={sep['U_perm_p']} (degenerate={sep['U_degenerate']})")

    if eff_rows:
        pd.DataFrame(eff_rows).to_csv(OUT / "effect_sizes_long.csv", index=False)
    if dir_rows:
        pd.DataFrame(dir_rows).to_csv(OUT / "directions_cosines.csv", index=False)

    null_rows, null_dists = [], {}
    for name in args.dense_names:
        df = _load(name)
        if df is None:
            print(f"[cell] skip dense {name} (no summaries)")
            continue
        rws, nls = shuffle_null(name, df)
        null_rows += rws
        null_dists.update(nls)
    if null_rows:
        pd.DataFrame(null_rows).to_csv(OUT / "shuffle_null.csv", index=False)
        np.savez(OUT / "shuffle_null_dist.npz", **null_dists)
        summary["shuffle_null"] = null_rows
        print(f"[cell] checkpoint-order null -> {OUT/'shuffle_null.csv'} (+ null dists)")

    if not args.skip_floor:
        floor_rows = []
        for name in args.names:
            if _load(name) is None:
                continue
            dim = MODEL_DIM[_model_key(name)]
            vec = gaussian_floor(dim)
            floor_rows += [{"model": name, "dim": dim, "feature": f, "floor_mean": float(v)}
                           for f, v in zip(FEATURE_NAMES, vec)]
        if floor_rows:
            pd.DataFrame(floor_rows).to_csv(OUT / "gaussian_floor.csv", index=False)
            print(f"[cell] isotropic Gaussian floor -> {OUT/'gaussian_floor.csv'}")

    (RES / "metrics" / "exp2_cell_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"[cell] done -> {OUT}")


if __name__ == "__main__":
    main()
