#!/usr/bin/env python
"""Grokking stage 2 (LIGHT/CPU, no torch): embedding matrices -> PH summaries + cached diagrams.

    uv run python scripts/run_grokking_track.py --config configs/grokking_main.yaml [--name <run>]

Per checkpoint, computes VR persistence on the p-point embedding cloud and records scalar H1
max/total persistence + loop count (matching Monod et al.) alongside our full 41-feature summary.
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from phlatent.topology import FEATURE_NAMES, barcode_summary, compute_vr
from phlatent.topology.persistence import strip_infinite


def _hk_scalars(dgms, k):
    hk = strip_infinite(dgms[k]) if len(dgms) > k else np.empty((0, 2))
    if hk.size == 0:
        return 0.0, 0.0, 0
    pers = hk[:, 1] - hk[:, 0]
    return float(pers.max()), float(pers.sum()), int(pers.size)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    name = args.name or cfg["name"]
    metric, maxdim = cfg.get("metric", "euclidean"), cfg.get("maxdim", 1)

    embdir = Path(cfg["checkpoints_dir"]) / name / "embeddings"
    files = sorted(embdir.glob("step_*.npy"), key=lambda p: int(p.stem.split("_")[1]))
    rows, cache = [], {}
    for f in files:
        step = int(f.stem.split("_")[1])
        dgms = compute_vr(np.load(f), metric=metric, maxdim=maxdim)
        cache[step] = dgms
        h1max, h1tot, h1n = _hk_scalars(dgms, 1)
        row = {"step": step, "h1_max_pers": h1max, "h1_total_pers": h1tot, "h1_loops": h1n,
               **dict(zip(FEATURE_NAMES, barcode_summary(dgms)))}
        if maxdim >= 2:
            h2max, h2tot, h2n = _hk_scalars(dgms, 2)
            row.update({"h2_max_pers": h2max, "h2_total_pers": h2tot, "h2_voids": h2n})
        rows.append(row)

    resdir = Path(cfg["results_dir"]) / "grokking"
    resdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(resdir / f"{name}_topo.parquet")
    with open(resdir / f"{name}_diagrams.pkl", "wb") as fh:
        pickle.dump(cache, fh)
    print(f"[grok-track] {name}: {len(rows)} checkpoints -> {resdir}/{name}_topo.parquet")


if __name__ == "__main__":
    main()
