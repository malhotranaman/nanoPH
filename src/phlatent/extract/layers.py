"""Choosing which transformer layers to probe. Pure (no torch).

``output_hidden_states=True`` returns a tuple of length ``n_layers + 1``; index 0 is the
embedding output and index ``i>=1`` is the output of transformer block ``i``. By default we
exclude the embedding layer and space ``k`` probes over the block outputs ``[1 .. n_layers]``.
"""
from __future__ import annotations

import numpy as np


def evenly_spaced_layers(n_layers: int, k: int = 5, include_embedding: bool = False) -> list[int]:
    """Return up to ``k`` evenly spaced hidden_states indices.

    (May return fewer than ``k`` if rounding collides, e.g. when ``n_layers`` is tiny.)
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    if n_layers < 1:
        raise ValueError("n_layers must be >= 1")
    lo = 0 if include_embedding else 1
    if k == 1:
        return [n_layers]
    idx = np.linspace(lo, n_layers, k)
    return sorted({int(round(x)) for x in idx})
