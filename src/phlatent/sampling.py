"""Subsampling point clouds. Pure (no torch).

Each (condition, layer) activation cloud is subsampled ``n_draws`` times to produce many barcodes
-> many summary vectors. This is what gives the classifier and the permutation tests a population
to work with (mirroring the source paper's K subsamples per layer), at our prompt-level scale.
"""
from __future__ import annotations

import numpy as np


def subsample_clouds(points: np.ndarray, size: int, n_draws: int, seed: int = 0, replace: bool = False):
    """Return ``n_draws`` subsamples of ``size`` rows drawn from ``points`` (``(n, dim)``).

    ``size`` is clamped to ``n``. With ``replace=False`` and ``size == n`` every draw is the full
    cloud (no variation) — for real runs keep ``size < n``.
    """
    points = np.asarray(points)
    n = points.shape[0]
    size = min(size, n)
    rng = np.random.default_rng(seed)
    return [points[rng.choice(n, size=size, replace=replace)] for _ in range(n_draws)]
