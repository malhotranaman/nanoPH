"""Training-dynamics analysis for Exp 2. Pure (no torch).

Operates on saved artifacts: the tidy summaries DataFrame (run, step, condition, layer, subsample,
+41 features), the behavior DataFrame (run, step, condition, refusal_rate, mean_len), and the cached
per-(step, condition, layer) diagrams. Reuses analysis.stats / analysis.trajectories /
topology.distances / topology.landscapes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..topology.distances import trajectory_velocity
from ..topology.landscapes import landscape_vector
from ..topology.persistence import strip_infinite
from .stats import bootstrap_ci, permutation_test
from .trajectories import correlate


# --- RQ1: trajectories with bootstrap CI bands ---

def trajectory_with_ci(df: pd.DataFrame, feature: str, run: str, condition: str, layer: int,
                       n_boot: int = 1000, ci: float = 95.0, seed: int = 0):
    """Return ``(steps, mean, lo, hi)`` for a feature over training, CI bootstrapped over subsamples."""
    sub = df[(df["run"] == run) & (df["condition"] == condition) & (df["layer"] == layer)]
    steps = np.array(sorted(sub["step"].unique()))
    mean, lo, hi = [], [], []
    for s in steps:
        m, l, h = bootstrap_ci(sub[sub["step"] == s][feature].to_numpy(), n_boot=n_boot, ci=ci, seed=seed)
        mean.append(m); lo.append(l); hi.append(h)
    return steps, np.array(mean), np.array(lo), np.array(hi)


# --- RQ1/3: Wasserstein topological velocity between consecutive checkpoints ---

def run_velocity(diagrams_by_step: dict[int, list[np.ndarray]], hom_deg: int, kind: str = "wasserstein"):
    """``diagrams_by_step``: step -> [H0, H1] full-cloud diagrams. Returns ``(steps[1:], velocities)``."""
    steps = sorted(diagrams_by_step)
    if len(steps) < 2:
        return np.array([]), np.array([])
    seq = [diagrams_by_step[s] for s in steps]
    return np.array(steps[1:]), trajectory_velocity(seq, hom_deg, kind)


# --- RQ2: persistence-landscape permutation test between two runs ---

def global_filtration_range(all_diagrams, q: float = 99.0) -> tuple[float, float]:
    """Common Banach grid for landscapes: 0 .. q-th percentile of finite deaths across all diagrams."""
    deaths = [strip_infinite(d)[:, 1] for dgms in all_diagrams for d in dgms if strip_infinite(d).size]
    if not deaths:
        return 0.0, 1.0
    return 0.0, float(np.percentile(np.concatenate(deaths), q))


def landscape_permutation(diagrams_a, diagrams_b, hom_deg: int, start: float, stop: float,
                          num_steps: int = 200, max_depth: int = 5, n_permutations: int = 1000, seed: int = 0):
    """Permutation test on landscape vectors of two populations of diagram-sets. Returns ``(stat, p)``."""
    A = np.vstack([landscape_vector(d, hom_deg, start, stop, num_steps, max_depth) for d in diagrams_a])
    B = np.vstack([landscape_vector(d, hom_deg, start, stop, num_steps, max_depth) for d in diagrams_b])
    return permutation_test(A, B, n_permutations=n_permutations, seed=seed)


def holm_bonferroni(pvalues) -> list[float]:
    """Holm-Bonferroni step-down FWER adjustment (no statsmodels dependency)."""
    p = np.asarray(pvalues, dtype=float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(running, 1.0)
    return adj.tolist()


# --- RQ3: topology <-> behavior correlation ---

def topology_behavior_table(summary_df: pd.DataFrame, behavior_df: pd.DataFrame,
                            features, conditions, layer: int) -> pd.DataFrame:
    """Pearson r between per-step feature means and per-step behavior metrics, per (run, condition)."""
    rows = []
    for run in sorted(summary_df["run"].unique()):
        for cond in conditions:
            beh = behavior_df[(behavior_df["run"] == run) & (behavior_df["condition"] == cond)].set_index("step")
            sdf = summary_df[(summary_df["run"] == run) & (summary_df["condition"] == cond) & (summary_df["layer"] == layer)]
            for metric in ("refusal_rate", "mean_len"):
                if metric not in beh.columns:
                    continue
                for feat in features:
                    rows.append({"run": run, "condition": cond, "layer": layer, "feature": feat,
                                 "behavior": metric, "pearson_r": correlate(sdf, feat, beh[metric])})
    return pd.DataFrame(rows)


# --- RQ3 (grokking): temporal alignment of topological vs behavioral change ---

def change_step(values, steps) -> int:
    """Step at which the largest consecutive change occurs."""
    values, steps = np.asarray(values, float), np.asarray(steps)
    if values.size < 2:
        return int(steps[0]) if steps.size else 0
    return int(steps[1:][int(np.argmax(np.abs(np.diff(values))))])


def temporal_alignment(topo_values, behav_values, steps) -> dict:
    """Does the topological change lead/coincide/lag the behavioral change? (negative lead_lag = topo leads)."""
    topo_step = change_step(topo_values, steps)
    behav_step = change_step(behav_values, steps)
    return {"topo_change_step": topo_step, "behavior_change_step": behav_step,
            "lead_lag_steps": topo_step - behav_step}


def _smooth(values, window: int = 5):
    v = np.asarray(values, dtype=float)
    if v.size < window or window < 2:
        return v
    pad = window // 2
    vp = np.pad(v, pad, mode="edge")  # edge-pad (not zero) to avoid boundary artifacts
    return np.convolve(vp, np.ones(window) / window, mode="valid")[: v.size]


def transition_step(values, steps, skip_frac: float = 0.1, window: int = 5) -> int:
    """Step of steepest change in a (lightly smoothed) series, *after* the initial memorization phase.

    Skipping the first ``skip_frac`` of steps avoids the early memorization-phase bump; taking the
    max |Δ| then captures the *main* transition for both monotonic curves (test accuracy) and
    peaked/non-monotonic ones (e.g. total H1 persistence spiking then collapsing during cleanup).
    """
    st = np.asarray(steps)
    v = _smooth(values, window)
    if v.size < 4 or st.size < 4:
        return int(st[0]) if st.size else 0
    d = np.abs(np.diff(v))
    start = min(int(skip_frac * d.size), d.size - 1)
    i = start + int(np.argmax(d[start:]))
    return int(st[1:][i])


def lead_lag(signal, reference, steps) -> dict:
    """Lead/lag of ``signal`` vs ``reference`` via the difference in their (midpoint) transition steps.

    Returns ``{"lead_steps", "signal_step", "reference_step"}`` where **lead_steps > 0 means the
    signal's transition PRECEDES the reference's (the signal leads)**; < 0 means it lags.
    """
    sig = np.asarray(signal, dtype=float)
    ref = np.asarray(reference, dtype=float)
    st = np.asarray(steps)
    if sig.size < 3 or ref.size < 3 or st.size < 3:
        return {"lead_steps": float("nan"), "signal_step": None, "reference_step": None}
    s_step = transition_step(sig, st)
    r_step = transition_step(ref, st)
    return {"lead_steps": float(r_step - s_step), "signal_step": s_step, "reference_step": r_step}
