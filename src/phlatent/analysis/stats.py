"""Permutation tests and bootstrap confidence intervals for topological summaries. Pure.

The default permutation statistic is the L2 distance between the two groups' mean vectors
(non-negative, so the test is one-sided: p = fraction of label-shuffles with statistic >= observed).
Use this on summary vectors or on flattened persistence-landscape vectors.
"""
from __future__ import annotations

import numpy as np


def _as_2d(a) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    return a[:, None] if a.ndim == 1 else a


def l2_mean_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a.mean(axis=0) - b.mean(axis=0)))


def permutation_test(group_a, group_b, statistic=l2_mean_diff, n_permutations: int = 1000, seed: int = 0):
    """Return ``(observed_statistic, p_value)`` by shuffling group labels.

    ``group_a``/``group_b`` are ``(n, k)`` (or ``(n,)``). ``statistic(a, b) -> float`` must be
    non-negative (larger = more separated).
    """
    rng = np.random.default_rng(seed)
    a, b = _as_2d(group_a), _as_2d(group_b)
    observed = statistic(a, b)
    pooled = np.vstack([a, b])
    n_a, n = a.shape[0], pooled.shape[0]
    count = sum(
        statistic(pooled[(idx := rng.permutation(n))[:n_a]], pooled[idx[n_a:]]) >= observed
        for _ in range(n_permutations)
    )
    return observed, (count + 1) / (n_permutations + 1)


def bootstrap_ci(values, n_boot: int = 1000, ci: float = 95.0, seed: int = 0):
    """Bootstrap CI of the mean. Returns ``(mean, lo, hi)``."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return 0.0, 0.0, 0.0
    means = np.array([rng.choice(values, size=values.size, replace=True).mean() for _ in range(n_boot)])
    lo, hi = np.percentile(means, [(100 - ci) / 2, 100 - (100 - ci) / 2])
    return float(values.mean()), float(lo), float(hi)


# --- Effect sizes (the primary metric for the cell-level analysis) ---------------------------------
# Univariate sizes act on two 1-D samples (a feature across cells); multivariate sizes act on two
# (n, k) matrices of cell-mean vectors. All are direction-signed where meaningful (a - b) and safe on
# tiny / zero-variance inputs (return 0.0 rather than NaN), matching the rest of this module.

def cohens_d(a, b) -> float:
    """Standardised mean difference (a - b) with pooled SD. 0.0 if undefined."""
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    na, nb = a.size, b.size
    if na < 2 or nb < 2:
        return 0.0
    pooled = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return 0.0 if pooled == 0 else float((a.mean() - b.mean()) / pooled)


def hedges_g(a, b) -> float:
    """Cohen's d with the small-sample bias correction J = 1 - 3/(4*dof - 1)."""
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    dof = a.size + b.size - 2
    d = cohens_d(a, b)
    return d if dof <= 0 else float((1.0 - 3.0 / (4.0 * dof - 1.0)) * d)


def cliffs_delta(a, b) -> float:
    """Non-parametric effect size in [-1, 1]: (#a>b - #a<b) / (na*nb). Robust to non-normality."""
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if a.size == 0 or b.size == 0:
        return 0.0
    return float(np.sign(a[:, None] - b[None, :]).sum() / (a.size * b.size))


def energy_distance(A, B) -> float:
    """Szekely-Rizzo energy distance between two point sets ``(na,k)``,``(nb,k)``.

    ``sqrt(2 E||X-Y|| - E||X-X'|| - E||Y-Y'||)``; >= 0, and 0 for identical sets. The primary
    *multivariate* effect size for the full 41-vector (no covariance inversion, stable when cells are
    few relative to dimension).
    """
    from scipy.spatial.distance import cdist
    A, B = _as_2d(A), _as_2d(B)
    if A.shape[0] == 0 or B.shape[0] == 0:
        return 0.0
    d2 = 2.0 * cdist(A, B).mean() - cdist(A, A).mean() - cdist(B, B).mean()
    return float(np.sqrt(max(d2, 0.0)))


def mahalanobis_effect(A, B, reg: float = 1e-3) -> float:
    """Mahalanobis distance between the two sets' means in the (ridge-regularised) pooled covariance.

    Reported as a *secondary* multivariate size; the ridge keeps it defined when the 41-dim pooled
    covariance is singular (few cells).
    """
    A, B = _as_2d(A), _as_2d(B)
    muA, muB = A.mean(0), B.mean(0)
    na, nb = A.shape[0], B.shape[0]
    if na < 2 or nb < 2:
        return float(np.linalg.norm(muA - muB))
    pooled = np.atleast_2d(((na - 1) * np.cov(A, rowvar=False) + (nb - 1) * np.cov(B, rowvar=False))
                           / (na + nb - 2))
    k = pooled.shape[0]
    pooled = pooled + reg * (np.trace(pooled) / max(k, 1)) * np.eye(k)   # ridge for invertibility
    diff = muA - muB
    return float(np.sqrt(max(diff @ np.linalg.pinv(pooled) @ diff, 0.0)))


def bootstrap_effect_ci(a, b, fn=cohens_d, n_boot: int = 1000, ci: float = 95.0, seed: int = 0):
    """Percentile bootstrap CI for any effect size ``fn(a, b)``. Resamples rows of a and b.

    Works for univariate (1-D a, b) and multivariate (2-D a, b) effect sizes. Returns ``(point, lo, hi)``.
    """
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    point = fn(a, b)
    na, nb = a.shape[0], b.shape[0]
    if na < 2 or nb < 2:
        return float(point), float(point), float(point)
    vals = [fn(a[rng.integers(0, na, na)], b[rng.integers(0, nb, nb)]) for _ in range(n_boot)]
    lo, hi = np.percentile(vals, [(100 - ci) / 2, 100 - (100 - ci) / 2])
    return float(point), float(lo), float(hi)
