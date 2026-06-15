"""Persistence landscapes (persim) on a FIXED grid, for averaging + permutation tests (Exp 2).

All landscapes compared/averaged must share ``start``/``stop``/``num_steps`` and be padded to a
common ``max_depth`` so they live in the same vector space. NOTE: the exact ``persim`` landscape
API is version-sensitive (we pin ``persim==0.3.8``); the thin wrappers here are verified at
install time by ``tests/`` and the Exp 2 stage, not on the Exp 1 critical path.
"""
from __future__ import annotations

import numpy as np

from .persistence import strip_infinite


def landscape_values(dgms, hom_deg: int, start: float, stop: float, num_steps: int = 500):
    """Return the raw landscape ``values`` array (depths x num_steps) for one homology degree."""
    from persim import PersLandscapeApprox  # local import: keeps module import cheap

    finite = [strip_infinite(d) for d in dgms]
    # guard empty / missing dimension so persim doesn't choke (returns a flat zero landscape)
    if hom_deg >= len(finite) or finite[hom_deg].shape[0] == 0:
        return np.zeros((1, num_steps))
    try:
        pla = PersLandscapeApprox(
            dgms=finite, hom_deg=hom_deg, start=start, stop=stop, num_steps=num_steps
        )
        vals = np.asarray(pla.values, dtype=float)
    except Exception:
        return np.zeros((1, num_steps))
    if vals.size == 0:
        return np.zeros((1, num_steps))
    return vals[None, :] if vals.ndim == 1 else vals


def landscape_vector(
    dgms, hom_deg: int, start: float, stop: float, num_steps: int = 500, max_depth: int = 5
):
    """Flatten a landscape to a fixed-length vector (pad/truncate to ``max_depth`` layers)."""
    vals = landscape_values(dgms, hom_deg, start, stop, num_steps)
    if vals.shape[0] >= max_depth:
        vals = vals[:max_depth]
    else:
        pad = np.zeros((max_depth - vals.shape[0], vals.shape[1]))
        vals = np.vstack([vals, pad])
    return vals.ravel()


def average_landscapes(dgms_list, hom_deg: int, start: float, stop: float, num_steps: int = 500, max_depth: int = 5):
    """Pointwise-mean landscape vector over many diagram-sets (for Exp 2 permutation tests).

    persim 0.3.8 has no ``average_approx``; this is the documented numpy fallback -- snap each
    landscape to a common ``(max_depth, num_steps)`` grid, then average across the list.
    """
    if not dgms_list:
        return np.zeros(max_depth * num_steps)
    vecs = [landscape_vector(d, hom_deg, start, stop, num_steps, max_depth) for d in dgms_list]
    return np.vstack(vecs).mean(axis=0)
