"""Non-topological geometric baselines for activation point clouds. Pure (no torch).

The ablation that matters most: if a plain first/second-moment summary of the cloud (centroid
location, total variance, mean pairwise distance) moves as much and as early as the persistent-
homology summary, then PH adds nothing. These primitives let the extraction pass record a geometric
trajectory alongside the topological one so the two can be compared head to head. Mirrors the
"benchmark every topological signal against geometric baselines (centroid drift, total variance)"
practice already used for Experiment 3.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import pdist


def centroid(points: np.ndarray) -> np.ndarray:
    """Mean vector of the cloud ``(n, d) -> (d,)``."""
    return np.asarray(points, dtype=float).mean(axis=0)


def centroid_drift(a: np.ndarray, b: np.ndarray) -> float:
    """Euclidean distance between the two clouds' centroids (a first-moment ``velocity``)."""
    return float(np.linalg.norm(centroid(a) - centroid(b)))


def total_variance(points: np.ndarray) -> float:
    """Trace of the covariance = sum of per-coordinate variances = E||x - mean||^2 (a second moment)."""
    pts = np.asarray(points, dtype=float)
    if pts.shape[0] < 2:
        return 0.0
    return float(pts.var(axis=0, ddof=1).sum())


def mean_pairwise_distance(points: np.ndarray, max_points: int = 400, seed: int = 0) -> float:
    """Mean Euclidean pairwise distance (a scale summary). Subsampled to ``max_points`` rows for O(n^2)."""
    pts = np.asarray(points, dtype=float)
    n = pts.shape[0]
    if n < 2:
        return 0.0
    if n > max_points:
        pts = pts[np.random.default_rng(seed).choice(n, size=max_points, replace=False)]
    return float(pdist(pts).mean())


def geometry_summary(points: np.ndarray, base_centroid: np.ndarray | None = None,
                     seed: int = 0) -> dict:
    """All geometric baselines for one cloud as a flat dict; optional drift from a base centroid."""
    out = {"total_variance": total_variance(points),
           "mean_pairwise_distance": mean_pairwise_distance(points, seed=seed)}
    if base_centroid is not None:
        out["centroid_shift_from_base"] = float(np.linalg.norm(centroid(points) - np.asarray(base_centroid, float)))
    return out
