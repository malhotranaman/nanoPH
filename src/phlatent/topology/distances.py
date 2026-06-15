"""Distances between persistence diagrams and "topological velocity" along a sequence.

Used for Exp 2: the Wasserstein distance between consecutive training-checkpoint diagrams
quantifies how fast the representation topology is moving. Computed per homology dimension.
Infinite bars are stripped first (these distances assume finite diagrams).
"""
from __future__ import annotations

import numpy as np
import persim

from .persistence import strip_infinite


def wasserstein(dgm_a: np.ndarray, dgm_b: np.ndarray) -> float:
    """2-Wasserstein distance between two single-dimension diagrams."""
    return float(persim.wasserstein(strip_infinite(dgm_a), strip_infinite(dgm_b)))


def bottleneck(dgm_a: np.ndarray, dgm_b: np.ndarray) -> float:
    """Bottleneck distance between two single-dimension diagrams."""
    return float(persim.bottleneck(strip_infinite(dgm_a), strip_infinite(dgm_b)))


def velocity(dgms_a, dgms_b, hom_deg: int, kind: str = "wasserstein") -> float:
    """Distance between the H_{hom_deg} diagrams of two barcode sets."""
    fn = wasserstein if kind == "wasserstein" else bottleneck
    return fn(dgms_a[hom_deg], dgms_b[hom_deg])


def trajectory_velocity(sequence, hom_deg: int, kind: str = "wasserstein") -> np.ndarray:
    """Velocities between consecutive diagram-sets in a sequence (length T -> T-1 values)."""
    return np.array([velocity(a, b, hom_deg, kind) for a, b in zip(sequence[:-1], sequence[1:])])
