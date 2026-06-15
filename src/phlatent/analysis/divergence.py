"""Information-theoretic divergences between output distributions. Pure (no torch).

Used to turn a checkpoint's next-token distribution over a fixed prompt set into a scalar
"function-change" signal: KL/JS from the base model, and JS between consecutive checkpoints
(a *behavioural velocity* commensurable with the topological Wasserstein velocity). All functions
act along the last axis and accept either a single distribution ``(V,)`` or a batch ``(..., V)``;
inputs are renormalised, so top-k-restricted (unnormalised) rows are fine.
"""
from __future__ import annotations

import numpy as np


def _norm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    p = np.clip(p, 0.0, None)
    s = p.sum(axis=-1, keepdims=True)
    s = np.where(s <= 0.0, 1.0, s)
    return p / s


def kl(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """KL(p || q) in nats along the last axis. ``0 log 0 = 0``; q floored at ``eps``."""
    p, q = _norm(p), _norm(q)
    terms = np.where(p > 0.0, p * (np.log(p + eps) - np.log(q + eps)), 0.0)
    return np.clip(terms.sum(axis=-1), 0.0, None)


def symmetric_kl(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Jeffreys divergence KL(p||q) + KL(q||p)."""
    return kl(p, q, eps) + kl(q, p, eps)


def js(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Jensen-Shannon divergence in BITS along the last axis (bounded in [0, 1]).

    Symmetric and always finite (m = (p+q)/2 is supported wherever either is), so it is the safe
    default for comparing two checkpoints' distributions.
    """
    p, q = _norm(p), _norm(q)
    m = 0.5 * (p + q)
    d = 0.5 * kl(p, m, eps) + 0.5 * kl(q, m, eps)   # nats
    return np.clip(d / np.log(2.0), 0.0, 1.0)        # -> bits, clip tiny FP overshoot
