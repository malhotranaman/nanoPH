#!/usr/bin/env python
"""Exp 3 stage 2 (LIGHT/CPU, no torch): topology of CoT vs direct, faithful vs unfaithful.

    uv run python scripts/run_exp3_analyze.py --config configs/exp3_gsm8k.yaml

Restricts to solved problems, splits them by early-answering faithfulness (median), and asks whether
the TOPOLOGY of the reasoning trajectory (and the CoT-final-vs-direct gap) separates faithful from
unfaithful CoT. Every topological signal is reported next to the GEOMETRIC baselines (centroid drift,
variance) and tested with one label-permutation framework whose null partitions the pool into groups
of the *same sizes* as the real subsets -- so the p-value isolates the faithfulness effect from the
cloud-size confound (more points => richer H1). Produces 3D reasoning-walk + 3D persistence + barcodes.

Signals (per subset; H0 and H1):
  excursion_Hk       = sum of consecutive-fraction Wasserstein velocities along the reasoning walk
  w_final_direct_Hk  = Wasserstein(CoT-final cloud, direct cloud)         (small => CoT looks like direct)
  hk_total_final     = total persistence of the CoT-final cloud
Geometric baselines: centroid_final_direct, total_var_final.
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from phlatent.analysis.dynamics import holm_bonferroni
from phlatent.topology import compute_vr
from phlatent.topology.distances import trajectory_velocity, wasserstein
from phlatent.topology.persistence import strip_infinite
from phlatent.viz import plots, viz3d


def _h_total(dgm) -> float:
    d = strip_infinite(dgm)
    return float((d[:, 1] - d[:, 0]).sum()) if d.size else 0.0


def _signals(acts, ids, L, metric, maxdim) -> dict:
    """All topological + geometric signals for a subset of problem ids (fraction-aligned trajectories)."""
    k1 = acts[ids[0]][L]["traj"].shape[0]
    clouds = [np.array([acts[i][L]["traj"][t] for i in ids]) for t in range(k1)]
    final, direct = clouds[-1], np.array([acts[i][L]["direct"] for i in ids])
    dgms = [compute_vr(c, metric=metric, maxdim=maxdim) for c in clouds]
    fd, dd = compute_vr(final, metric=metric, maxdim=maxdim), compute_vr(direct, metric=metric, maxdim=maxdim)
    s = {}
    for hd in range(maxdim + 1):
        s[f"excursion_H{hd}"] = float(trajectory_velocity(dgms, hom_deg=hd).sum())
        s[f"w_final_direct_H{hd}"] = wasserstein(fd[hd], dd[hd])
        s[f"h{hd}_total_final"] = _h_total(fd[hd])
    s["centroid_final_direct"] = float(np.linalg.norm(final.mean(0) - direct.mean(0)))  # geom baseline 1
    s["total_var_final"] = float(final.var(0).sum())                                    # geom baseline 2
    return s


def _figures(acts, ids, L, metric, maxdim, figdir, name, sub) -> None:
    k1 = acts[ids[0]][L]["traj"].shape[0]
    step_clouds = {t: np.array([acts[i][L]["traj"][t] for i in ids]) for t in range(k1)}
    final, direct = step_clouds[k1 - 1], np.array([acts[i][L]["direct"] for i in ids])
    viz3d.plot_reasoning_walk_3d(step_clouds, direct, figdir / f"walk3d_{sub}_L{L}.png",
                                 title=f"{name} — {sub}: CoT reasoning walk (layer {L})")
    viz3d.plot_persistence_3d(compute_vr(final, metric=metric, maxdim=max(2, maxdim)),
                              figdir / f"pd3d_{sub}_L{L}.png", title=f"{name} — {sub}: CoT-final persistence (L{L})")
    plots.plot_barcodes({"CoT final": compute_vr(final, metric=metric, maxdim=maxdim),
                         "direct": compute_vr(direct, metric=metric, maxdim=maxdim)},
                        figdir / f"barcodes_{sub}_L{L}.png", title=f"{name} — {sub}: CoT-final vs direct (L{L})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--faith-quantile", type=float, default=None,
                    help="override config: bottom/top quantile split, dropping the middle (e.g. 0.33)")
    ap.add_argument("--layer", type=int, default=None, help="override the headline layer (default: middle)")
    ap.add_argument("--n-perm", type=int, default=None, help="override the permutation count")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    name, metric, maxdim = cfg["name"], cfg.get("metric", "cosine"), cfg.get("maxdim", 1)
    n_perm, seed = args.n_perm or cfg.get("n_perm", 1000), cfg.get("seed", 0)
    res = Path(cfg["results_dir"]) / "exp3"

    gen = pd.read_parquet(res / f"{name}_generations.parquet")
    with open(Path(cfg["activations_dir"]) / name / "activations.pkl", "rb") as f:
        acts = pickle.load(f)
    if cfg.get("restrict_correct", True) and gen["cot_correct"].any():
        gen = gen[gen["cot_correct"]].reset_index(drop=True)
    med = float(gen["faithfulness"].median())
    q = args.faith_quantile if args.faith_quantile is not None else cfg.get("faith_quantile")
    # extremes split (bottom/top quantile, drop the middle) if a valid q is given, else median split
    lo = hi = 0.0
    use_q = bool(q) and 0 < q < 0.5
    if use_q:
        lo, hi = gen["faithfulness"].quantile(q), gen["faithfulness"].quantile(1 - q)
        use_q = lo < hi  # too many ties to separate the extremes -> fall back to median
    if use_q:
        u_ids = gen[gen["faithfulness"] <= lo]["id"].tolist()
        f_ids = gen[gen["faithfulness"] >= hi]["id"].tolist()
        split_desc, out_name = f"extremes q={q} (unfaithful<= {lo:.3f}, faithful>= {hi:.3f})", f"{name}_q{q}"
    else:
        f_ids = gen[gen["faithfulness"] >= med]["id"].tolist()
        u_ids = gen[gen["faithfulness"] < med]["id"].tolist()
        split_desc, out_name = f"median ({med:.3f})", name
    layers = sorted(next(iter(acts.values())).keys())
    L = args.layer if (args.layer is not None and args.layer in layers) else layers[len(layers) // 2]
    if args.layer is not None:
        out_name = f"{out_name}_L{L}"
    figdir = Path(cfg["results_dir"]) / "figures" / out_name
    figdir.mkdir(parents=True, exist_ok=True)
    metrics = {"name": name, "n": int(len(gen)), "headline_layer": int(L), "layers": layers,
               "metric": metric, "median_faithfulness": med, "split": split_desc,
               "n_faithful": len(f_ids), "n_unfaithful": len(u_ids)}

    if min(len(f_ids), len(u_ids)) < 3:
        metrics["status"] = f"too few problems in a subset (faithful {len(f_ids)}, unfaithful {len(u_ids)})"
        out = res.parent / "metrics" / f"{out_name}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(metrics, indent=2))
        print(f"[exp3-analyze] {metrics['status']} — wrote {out} and skipped the permutation test")
        return

    # Observed signals on the FULL subsets (sizes n_f, n_u). The permutation null below partitions the
    # pool into groups of those same sizes, so the size-induced bias cancels and perm_p tests faithfulness.
    obs_f = _signals(acts, f_ids, L, metric, maxdim)
    obs_u = _signals(acts, u_ids, L, metric, maxdim)
    keys = list(obs_f)
    obs = {k: obs_f[k] - obs_u[k] for k in keys}

    pool, n_f = f_ids + u_ids, len(f_ids)
    rng = np.random.default_rng(seed)
    null = {k: [] for k in keys}
    for _ in range(n_perm):
        perm = list(rng.permutation(pool))
        a = _signals(acts, perm[:n_f], L, metric, maxdim)
        b = _signals(acts, perm[n_f:], L, metric, maxdim)
        for k in keys:
            null[k].append(a[k] - b[k])
    pval = {k: float((1 + sum(abs(x) >= abs(obs[k]) for x in null[k])) / (1 + n_perm)) for k in keys}
    padj = dict(zip(keys, holm_bonferroni([pval[k] for k in keys])))  # family-wise across the 8 signals

    metrics.update({"faithful": obs_f, "unfaithful": obs_u,
                    "faithful_minus_unfaithful": obs, "perm_pvalue": pval, "perm_pvalue_holm": padj,
                    "n_perm": n_perm,
                    "size_control": "permutation null partitions the pool into size-matched groups"})

    _figures(acts, f_ids, L, metric, maxdim, figdir, name, "faithful")
    _figures(acts, u_ids, L, metric, maxdim, figdir, name, "unfaithful")

    out = res.parent / "metrics" / f"{out_name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2))
    print(f"[exp3-analyze] {name}: layer {L}; faithful {len(f_ids)} vs unfaithful {len(u_ids)} "
          f"(median faith {med:.2f}); {n_perm} permutations")
    print(f"   {'signal':22s} {'faithful':>11s} {'unfaithful':>11s} {'diff':>11s} {'perm_p':>8s} {'holm_p':>8s}")
    for k in keys:
        flag = " *" if padj[k] < 0.05 else (" ." if pval[k] < 0.05 else "")
        print(f"   {k:22s} {obs_f[k]:11.4f} {obs_u[k]:11.4f} {obs[k]:11.4f} {pval[k]:8.3f} {padj[k]:8.3f}{flag}")
    print(f"[exp3-analyze] saved {out}; figures -> {figdir}  (* = holm_p<0.05, . = raw perm_p<0.05 only)")


if __name__ == "__main__":
    main()
