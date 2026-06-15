"""Persist activation point clouds as ``.npz`` + a JSON metadata sidecar. Pure (no torch).

These saved files are the hand-off artifact between the heavy (extraction) and light
(topology/analysis) halves of the project. The metadata sidecar records everything needed to
reproduce and interpret the activations.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def hash_prompts(prompts) -> str:
    """Stable short hash of a prompt list (goes into metadata to detect set changes)."""
    h = hashlib.sha256()
    for p in prompts:
        h.update(str(p).encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:16]


def _npz_path(path) -> Path:
    path = Path(path)
    return path if path.suffix == ".npz" else path.with_suffix(".npz")


def save_activations(path, layer_arrays: dict[int, np.ndarray], metadata: dict | None = None) -> Path:
    """Save ``{layer_index: (n, dim) array}`` to ``path.npz`` and metadata to ``path.json``."""
    path = _npz_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"layer_{int(k)}": np.asarray(v, dtype=np.float32) for k, v in layer_arrays.items()}
    np.savez_compressed(path, **arrays)
    meta = dict(metadata or {})
    meta["layers"] = sorted(int(k) for k in layer_arrays)
    meta["shapes"] = {int(k): list(np.asarray(v).shape) for k, v in layer_arrays.items()}
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    return path


def load_activations(path) -> tuple[dict[int, np.ndarray], dict]:
    """Inverse of :func:`save_activations`. Returns ``({layer: array}, metadata)``."""
    path = _npz_path(path)
    with np.load(path) as data:
        arrays = {int(k.split("_", 1)[1]): data[k] for k in data.files if k.startswith("layer_")}
    meta_path = path.with_suffix(".json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return arrays, meta
