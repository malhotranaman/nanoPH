"""Vietoris-Rips persistence via ripser. Pure (no torch).

The point cloud is one last-token activation vector per prompt (shape ``(n_prompts, dim)``).
``metric`` is a config switch: default ``"euclidean"`` (the source paper's main results);
``"cosine"`` is a defensible magnitude-invariant variant for high-dim activations.
"""
from __future__ import annotations

import numpy as np
from ripser import ripser


def compute_vr(
    points: np.ndarray,
    *,
    metric: str = "euclidean",
    maxdim: int = 1,
    thresh: float = np.inf,
    coeff: int = 2,
) -> list[np.ndarray]:
    """Compute VR persistence diagrams for a point cloud.

    Returns ``dgms``: a list of length ``maxdim + 1`` where ``dgms[k]`` is the ``(n_k, 2)``
    array of (birth, death) pairs for homology dimension ``k``. The single essential H0
    component has ``death = inf``; strip it with :func:`strip_infinite` before computing
    summary statistics or diagram distances.
    """
    import warnings

    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2:
        raise ValueError(f"points must be 2D (n, dim); got shape {points.shape}")
    if points.shape[0] < 2:
        raise ValueError(f"need >= 2 points to build a filtration; got {points.shape[0]}")
    with warnings.catch_warnings():
        # high-dim activation clouds legitimately have far more columns (dim) than rows (points)
        warnings.filterwarnings("ignore", message="The input point cloud has more columns than rows")
        result = ripser(points, maxdim=maxdim, thresh=thresh, coeff=coeff, metric=metric)
    return result["dgms"]


def strip_infinite(dgm: np.ndarray) -> np.ndarray:
    """Drop bars with non-finite death (the essential class). Returns a ``(m, 2)`` array."""
    dgm = np.asarray(dgm, dtype=float)
    if dgm.size == 0:
        return dgm.reshape(0, 2)
    return dgm[np.isfinite(dgm[:, 1])]


def finite_diagrams(dgms: list[np.ndarray]) -> list[np.ndarray]:
    """Apply :func:`strip_infinite` to every diagram in a list."""
    return [strip_infinite(d) for d in dgms]
