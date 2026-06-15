"""Pure topology layer (no torch). Operates on activations already saved to disk.

Public API:
    compute_vr, strip_infinite, finite_diagrams      (persistence.py)
    FEATURE_NAMES, N_FEATURES, barcode_summary, summarize_many   (summary.py)
    wasserstein, bottleneck, velocity, trajectory_velocity       (distances.py)
    landscape_values, landscape_vector               (landscapes.py)
"""
from .persistence import compute_vr, finite_diagrams, strip_infinite
from .summary import FEATURE_NAMES, N_FEATURES, barcode_summary, summarize_many
from .distances import wasserstein, bottleneck, velocity, trajectory_velocity

__all__ = [
    "compute_vr", "finite_diagrams", "strip_infinite",
    "FEATURE_NAMES", "N_FEATURES", "barcode_summary", "summarize_many",
    "wasserstein", "bottleneck", "velocity", "trajectory_velocity",
]
