"""Cell-level (de-pseudoreplicated) analysis of Exp 2 barcode summaries. Pure (no torch).

The fix for the overlapping-subsample over-powering: collapse the B=64 subsample vectors of each cell
``(run, step, condition, layer)`` to ONE mean vector ``z-bar`` (``aggregate_cells``), then do every
comparison at the cell / trajectory level. On these cell means this module provides:
  * the objective-separation statistic U and its TRAJECTORY-level permutation test (needs replicate
    trajectories -- e.g. the 3 seeds -- to have power; with one trajectory per objective the all-pairs
    U is invariant to relabelling and the test is degenerate, which we detect and report);
  * the mean trajectory as a DIRECTION (net displacement + pairwise cosines between objectives);
  * a checkpoint-ORDER permutation null for the early-shock burst (shuffle the time axis -> the early
    concentration of velocity disappears).
Reuses ``topology.distances.trajectory_velocity`` for the diagram-based variant.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..topology.summary import FEATURE_NAMES

CELL_KEYS = ["run", "step", "condition", "layer"]


# --- aggregation: 64 subsample vectors -> one cell-mean vector z-bar -------------------------------

def aggregate_cells(df: pd.DataFrame, feature_names=FEATURE_NAMES) -> pd.DataFrame:
    """One row per cell ``(run, step, condition, layer)`` holding the mean of its subsample vectors.

    Adds ``n_sub`` (subsamples averaged). This ``z-bar`` is the unit of all cell-level inference.
    """
    feats = list(feature_names)
    grouped = df.groupby(CELL_KEYS, dropna=False)
    cells = grouped[feats].mean()
    cells["n_sub"] = grouped.size()          # index-aligned: one count per cell
    return cells.reset_index()


def standardize_cells(cells: pd.DataFrame, feature_names=FEATURE_NAMES) -> pd.DataFrame:
    """Z-score the feature columns across all of a model's cells, so multivariate distances/velocities
    are comparable across models and not dominated by large-magnitude features (matches PCA/classifier).
    Per-feature univariate effect sizes are scale-invariant, so they are unaffected by this.
    """
    from sklearn.preprocessing import StandardScaler
    feats = list(feature_names)
    out = cells.copy()
    out[feats] = StandardScaler().fit_transform(cells[feats].to_numpy())
    return out


def cell_trajectory(cells: pd.DataFrame, run: str, condition: str, layer: int,
                    feature_names=FEATURE_NAMES):
    """``(steps, M)`` for one ``(run, condition, layer)``: ``M`` is the ``(T, k)`` cell-mean trajectory."""
    mask = (cells["run"] == run) & (cells["condition"] == condition) & (cells["layer"] == layer)
    sub = cells[mask].sort_values(by="step")
    return sub["step"].to_numpy(), sub[list(feature_names)].to_numpy(dtype=float)


def group_trajectories(cells: pd.DataFrame, condition: str, layer: int,
                       feature_names=FEATURE_NAMES, runs=None) -> dict:
    """``{run -> (T, k)}`` cell-mean trajectories for the given condition/layer (one parquet/seed)."""
    runs = runs if runs is not None else sorted(cells["run"].unique())
    out = {}
    for run in runs:
        _, M = cell_trajectory(cells, run, condition, layer, feature_names)
        if M.shape[0]:
            out[run] = M
    return out


# --- objective-separation statistic U + trajectory-level permutation -------------------------------

def _as_list(v):
    return [v] if isinstance(v, np.ndarray) else list(v)


def _mean_traj(trajs: list[np.ndarray]) -> np.ndarray:
    T = min(t.shape[0] for t in trajs)                      # align on common length from the start
    return np.mean([t[:T] for t in trajs], axis=0)


def objective_separation_U(group_trajs: dict) -> float:
    """U = sum_t sum_{objective pairs} || zbar_a(t) - zbar_b(t) ||^2 on the per-objective MEAN trajectories.

    ``group_trajs``: ``{objective -> (T,k) array  OR  list of replicate (T,k) arrays}``.
    """
    means = {o: _mean_traj(_as_list(v)) for o, v in group_trajs.items()}
    T = min(M.shape[0] for M in means.values())
    objs = list(means)
    U = 0.0
    for i in range(len(objs)):
        for j in range(i + 1, len(objs)):
            D = means[objs[i]][:T] - means[objs[j]][:T]
            U += float((D * D).sum())
    return U


def objective_separation_permutation(group_trajs: dict, n_perm: int = 2000, seed: int = 0,
                                     return_null: bool = False) -> dict:
    """Permutation test for U: relabel whole trajectories across objectives (size-preserving partition).

    Needs >=2 replicate trajectories for at least one objective; otherwise U is invariant to relabelling
    (``degenerate=True``, ``p=nan``). p = (1 + #{U_perm >= U_obs}) / (1 + n_perm) (Phipson-Smyth).
    With ``return_null`` the full null distribution is added under ``null_dist`` (for histograms).
    """
    labels, trajs = [], []
    for o, v in group_trajs.items():
        for t in _as_list(v):
            labels.append(o); trajs.append(t)
    counts = {o: len(_as_list(v)) for o, v in group_trajs.items()}
    U_obs = objective_separation_U(group_trajs)
    degenerate = max(counts.values()) <= 1
    if degenerate:
        out = {"U": U_obs, "p": float("nan"), "n_perm": 0, "n_rep": counts,
               "degenerate": True, "null_mean": float("nan")}
        return {**out, "null_dist": []} if return_null else out

    rng = np.random.default_rng(seed)
    objs = list(group_trajs); sizes = [counts[o] for o in objs]
    n = len(trajs)
    nulls = np.empty(n_perm)
    for b in range(n_perm):
        perm = rng.permutation(n)
        regrouped, start = {}, 0
        for o, sz in zip(objs, sizes):
            regrouped[o] = [trajs[perm[start + i]] for i in range(sz)]
            start += sz
        nulls[b] = objective_separation_U(regrouped)
    p = (1 + int(np.sum(nulls >= U_obs))) / (1 + n_perm)
    out = {"U": U_obs, "p": float(p), "n_perm": n_perm, "n_rep": counts, "degenerate": False,
           "null_mean": float(nulls.mean()), "null_q95": float(np.percentile(nulls, 95))}
    return {**out, "null_dist": nulls.tolist()} if return_null else out


# --- mean trajectory as a direction ---------------------------------------------------------------

def mean_displacement(traj: np.ndarray) -> np.ndarray:
    """Net motion in feature space over training: ``zbar(T) - zbar(0)`` for a ``(T,k)`` trajectory."""
    traj = np.asarray(traj, float)
    return traj[-1] - traj[0]


def displacement_directions(group_trajs: dict) -> dict:
    """``{objective -> net displacement vector}`` of each objective's mean trajectory."""
    return {o: mean_displacement(_mean_traj(_as_list(v))) for o, v in group_trajs.items()}


def direction_cosines(disps: dict):
    """Pairwise cosine similarity of objective displacement directions. Returns ``(labels, matrix)``."""
    labels = list(disps)
    V = np.array([disps[o] for o in labels], dtype=float)
    norm = np.linalg.norm(V, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    U = V / norm
    return labels, U @ U.T


# --- checkpoint-order null for the early-shock burst ----------------------------------------------

def step_velocity(traj: np.ndarray) -> np.ndarray:
    """Consecutive-checkpoint L2 speed of a ``(T,k)`` cell-mean trajectory -> ``(T-1,)``."""
    traj = np.asarray(traj, float)
    if traj.shape[0] < 2:
        return np.array([])
    return np.linalg.norm(np.diff(traj, axis=0), axis=1)


def early_concentration(velocity, frac: float = 1.0 / 3.0) -> float:
    """Fraction of total speed in the first ``frac`` of the trajectory (early burst -> near 1)."""
    v = np.asarray(velocity, float)
    tot = v.sum()
    if v.size == 0 or tot <= 0:
        return 0.0
    k = max(1, int(np.ceil(frac * v.size)))
    return float(v[:k].sum() / tot)


def peak_fraction(velocity) -> float:
    """Position of the speed peak as a fraction of the window (0 = earliest)."""
    v = np.asarray(velocity, float)
    return float(np.argmax(v) / (v.size - 1)) if v.size > 1 else 0.0


def checkpoint_order_null(traj: np.ndarray, n_shuffles: int = 2000, seed: int = 0,
                          frac: float = 1.0 / 3.0, n_samples: int = 40) -> dict:
    """Shuffle the CHECKPOINT ORDER and recompute velocity: is the early speed concentration real?

    Faithful to "permute the checkpoint order": each shuffle reorders the trajectory rows and recomputes
    the consecutive-step velocity, so the set of consecutive pairs genuinely changes. Returns the observed
    velocity + early-concentration, the null distribution, p, and a few sampled shuffled velocity curves
    (index-aligned) for plotting.
    """
    traj = np.asarray(traj, float)
    obs_vel = step_velocity(traj)
    obs_conc = early_concentration(obs_vel, frac)
    rng = np.random.default_rng(seed)
    nulls = np.empty(n_shuffles)
    samples = []
    for b in range(n_shuffles):
        v = step_velocity(traj[rng.permutation(traj.shape[0])])
        nulls[b] = early_concentration(v, frac)
        if b < n_samples:
            samples.append(v)
    p = (1 + int(np.sum(nulls >= obs_conc))) / (1 + n_shuffles)
    return {"velocity": obs_vel, "obs_concentration": obs_conc, "p": float(p),
            "null_concentration": nulls, "samples": samples,
            "null_mean": float(nulls.mean()), "peak_fraction": peak_fraction(obs_vel)}


def checkpoint_order_null_diagrams(seq, hom_deg: int, n_shuffles: int = 1000, seed: int = 0,
                                   frac: float = 1.0 / 3.0, return_null: bool = False) -> dict:
    """Checkpoint-order null on the Wasserstein velocity of a sequence of full diagram-sets.

    ``seq`` is the per-checkpoint list of ``[H0, H1]`` diagrams (sorted by step). This is the faithful
    early-shock metric (the topological ``velocity'' the dense burst figures use): we reorder the
    checkpoints, recompute the consecutive-step Wasserstein velocity, and test whether the observed early
    concentration exceeds the time-shuffled null. Returns the same fields as ``checkpoint_order_null``.
    """
    from ..topology.distances import trajectory_velocity
    obs_v = trajectory_velocity(seq, hom_deg)
    obs_c = early_concentration(obs_v, frac)
    rng = np.random.default_rng(seed)
    n = len(seq)
    nulls = np.empty(n_shuffles)
    for b in range(n_shuffles):
        order = rng.permutation(n)
        nulls[b] = early_concentration(trajectory_velocity([seq[i] for i in order], hom_deg), frac)
    p = (1 + int(np.sum(nulls >= obs_c))) / (1 + n_shuffles)
    out = {"velocity": obs_v, "obs_concentration": float(obs_c), "p": float(p),
           "null_mean": float(nulls.mean()), "null_std": float(nulls.std()),
           "null_p95": float(np.percentile(nulls, 95)), "peak_fraction": peak_fraction(obs_v)}
    return {**out, "null_dist": nulls.astype(float)} if return_null else out


def concentration_pvalue(velocity, n_shuffles: int = 2000, seed: int = 0,
                         frac: float = 1.0 / 3.0) -> dict:
    """Value-permutation null for any 1-D velocity (e.g. Wasserstein): are the big jumps early?

    Cheaper companion to ``checkpoint_order_null`` for an externally computed velocity series; permutes
    the POSITIONS of the velocity values and recomputes early concentration.
    """
    v = np.asarray(velocity, float)
    obs = early_concentration(v, frac)
    rng = np.random.default_rng(seed)
    nulls = np.array([early_concentration(v[rng.permutation(v.size)], frac) for _ in range(n_shuffles)])
    p = (1 + int(np.sum(nulls >= obs))) / (1 + n_shuffles)
    return {"obs_concentration": obs, "p": float(p), "null_mean": float(nulls.mean())}
