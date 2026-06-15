"""The 41-dimensional barcode summary vector.

OUR construction: Fay et al. (ICLR 2026) describe the taxonomy (moments of births / deaths /
persistences, bar counts, total persistence, persistence entropy, scale-invariant ratios)
but never publish the itemised 41, and there is no public code. Document this in the report.

Conventions:
- Compute on FINITE bars (strip the essential infinite H0 bar first).
- In Vietoris-Rips, all H0 births are 0, so H0 persistence == H0 death; every H0 statistic is
  therefore computed on death values.
- NaN-safe: undefined statistics (std/skew of <2 bars, entropy of empty, ratios with 0
  denominator) return 0.0, so the vector is always finite and length 41.

The adversarial "topological compression" signature maps to named coordinates:
    fewer loops      -> ``h1_n_bars`` lower
    later 0-deaths   -> ``h0_death_{mean,median,max,...}`` higher
    lower entropy    -> ``h0_persistence_entropy`` and ``h1_pers_entropy`` lower
"""
from __future__ import annotations

import numpy as np

from .persistence import strip_infinite

H0_FEATURES = [
    "h0_n_bars",
    "h0_death_mean", "h0_death_std", "h0_death_median", "h0_death_min", "h0_death_max",
    "h0_death_sum", "h0_death_q25", "h0_death_q75", "h0_death_iqr", "h0_death_range",
    "h0_death_skew", "h0_death_kurtosis", "h0_death_cv",
    "h0_persistence_entropy",
    "h0_death_second_max", "h0_death_gap", "h0_death_p90", "h0_death_p10",
]  # 19

H1_FEATURES = [
    "h1_n_bars",
    "h1_birth_mean", "h1_birth_std", "h1_birth_median", "h1_birth_min", "h1_birth_max",
    "h1_birth_sum",
    "h1_death_mean", "h1_death_std", "h1_death_median", "h1_death_min", "h1_death_max",
    "h1_pers_mean", "h1_pers_std", "h1_pers_median", "h1_pers_min", "h1_pers_max",
    "h1_pers_sum",
    "h1_pers_entropy", "h1_pers_gap", "h1_birth_death_ratio_mean",
]  # 21

CROSS_FEATURES = ["h1_h0_bar_ratio"]  # 1

FEATURE_NAMES = H0_FEATURES + H1_FEATURES + CROSS_FEATURES
assert len(FEATURE_NAMES) == 41, f"expected 41 features, got {len(FEATURE_NAMES)}"
N_FEATURES = len(FEATURE_NAMES)


# --- small NaN-safe statistic helpers (population moments; defined for std>0) ---

def _persistence_entropy(lengths: np.ndarray) -> float:
    lengths = np.asarray(lengths, dtype=float)
    lengths = lengths[lengths > 0]
    total = lengths.sum()
    if total <= 0 or lengths.size == 0:
        return 0.0
    p = lengths / total
    return float(-(p * np.log(p)).sum())


def _skew(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    s = x.std()
    if x.size < 2 or s == 0:
        return 0.0
    return float((((x - x.mean()) / s) ** 3).mean())


def _kurtosis(x: np.ndarray) -> float:
    """Excess kurtosis (normal -> 0)."""
    x = np.asarray(x, dtype=float)
    s = x.std()
    if x.size < 2 or s == 0:
        return 0.0
    return float((((x - x.mean()) / s) ** 4).mean() - 3.0)


def _h0_features(h0: np.ndarray) -> dict[str, float]:
    d = np.sort(strip_infinite(h0)[:, 1]) if np.asarray(h0).size else np.empty(0)
    n = d.size
    if n == 0:
        return {name: 0.0 for name in H0_FEATURES}
    mean, std = float(d.mean()), float(d.std())
    dmin, dmax = float(d.min()), float(d.max())
    q25, q75 = (float(v) for v in np.percentile(d, [25, 75]))
    p10, p90 = (float(v) for v in np.percentile(d, [10, 90]))
    second_max = float(d[-2]) if n >= 2 else 0.0
    return {
        "h0_n_bars": float(n),
        "h0_death_mean": mean,
        "h0_death_std": std,
        "h0_death_median": float(np.median(d)),
        "h0_death_min": dmin,
        "h0_death_max": dmax,
        "h0_death_sum": float(d.sum()),
        "h0_death_q25": q25,
        "h0_death_q75": q75,
        "h0_death_iqr": q75 - q25,
        "h0_death_range": dmax - dmin,
        "h0_death_skew": _skew(d),
        "h0_death_kurtosis": _kurtosis(d),
        "h0_death_cv": std / mean if mean > 0 else 0.0,
        "h0_persistence_entropy": _persistence_entropy(d),
        "h0_death_second_max": second_max,
        "h0_death_gap": dmax - second_max,
        "h0_death_p90": p90,
        "h0_death_p10": p10,
    }


def _h1_features(h1: np.ndarray) -> dict[str, float]:
    h1 = strip_infinite(h1)
    n = h1.shape[0]
    if n == 0:
        return {name: 0.0 for name in H1_FEATURES}
    births, deaths = h1[:, 0], h1[:, 1]
    pers = deaths - births
    pers_sorted = np.sort(pers)
    pmax = float(pers_sorted[-1])
    psecond = float(pers_sorted[-2]) if n >= 2 else 0.0
    valid = deaths > 0
    bd_ratio = float((births[valid] / deaths[valid]).mean()) if valid.any() else 0.0
    return {
        "h1_n_bars": float(n),
        "h1_birth_mean": float(births.mean()),
        "h1_birth_std": float(births.std()),
        "h1_birth_median": float(np.median(births)),
        "h1_birth_min": float(births.min()),
        "h1_birth_max": float(births.max()),
        "h1_birth_sum": float(births.sum()),
        "h1_death_mean": float(deaths.mean()),
        "h1_death_std": float(deaths.std()),
        "h1_death_median": float(np.median(deaths)),
        "h1_death_min": float(deaths.min()),
        "h1_death_max": float(deaths.max()),
        "h1_pers_mean": float(pers.mean()),
        "h1_pers_std": float(pers.std()),
        "h1_pers_median": float(np.median(pers)),
        "h1_pers_min": float(pers.min()),
        "h1_pers_max": pmax,
        "h1_pers_sum": float(pers.sum()),
        "h1_pers_entropy": _persistence_entropy(pers),
        "h1_pers_gap": pmax - psecond,
        "h1_birth_death_ratio_mean": bd_ratio,
    }


def barcode_summary(dgms: list[np.ndarray]) -> np.ndarray:
    """Map persistence diagrams to the length-41 summary vector (float64), in FEATURE_NAMES order.

    ``dgms[0]`` is H0 and ``dgms[1]`` is H1 (as returned by :func:`compute_vr`). Missing
    dimensions are treated as empty.
    """
    h0 = np.asarray(dgms[0], dtype=float) if len(dgms) > 0 else np.empty((0, 2))
    h1 = np.asarray(dgms[1], dtype=float) if len(dgms) > 1 else np.empty((0, 2))
    feats = {**_h0_features(h0), **_h1_features(h1)}
    n_h0, n_h1 = feats["h0_n_bars"], feats["h1_n_bars"]
    feats["h1_h0_bar_ratio"] = float(n_h1 / n_h0) if n_h0 > 0 else 0.0
    return np.array([feats[name] for name in FEATURE_NAMES], dtype=np.float64)


def summarize_many(dgms_list: list[list[np.ndarray]]) -> np.ndarray:
    """Stack summary vectors for a list of diagrams into a ``(len, 41)`` matrix."""
    if not dgms_list:
        return np.empty((0, N_FEATURES))
    return np.vstack([barcode_summary(d) for d in dgms_list])
