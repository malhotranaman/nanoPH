#!/usr/bin/env python
"""Stage 2 (LIGHT / CPU, no torch): saved activations -> 41-dim barcode summaries (tidy parquet).

    uv run python scripts/run_topology.py --config configs/exp1_smoke.yaml

Subsamples each (condition, layer) cloud n_subsamples times -> a barcode + 41-vector per draw.
Also saves an example barcode figure for the middle probed layer.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from phlatent.config import load_exp1
from phlatent.extract.io import load_activations
from phlatent.sampling import subsample_clouds
from phlatent.topology import FEATURE_NAMES, barcode_summary, compute_vr
from phlatent.viz import plot_barcodes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    cfg = load_exp1(ap.parse_args().config)
    t = cfg.topology
    actdir = Path(cfg.activations_dir) / cfg.name

    rows = []
    example_dgms: dict[str, list] = {}
    layers_seen: list[int] = []
    for cond in ("clean", "adversarial"):
        arrays, _meta = load_activations(actdir / cond)
        layers_seen = sorted(arrays)
        for layer in layers_seen:
            pts = arrays[layer]
            size = t.subsample_size or max(2, round(t.subsample_fraction * pts.shape[0]))
            clouds = subsample_clouds(pts, size, t.n_subsamples, seed=t.seed + layer, replace=False)
            for j, cloud in enumerate(clouds):
                dgms = compute_vr(cloud, metric=t.metric, maxdim=t.maxdim, thresh=t.thresh)
                feats = barcode_summary(dgms)
                rows.append({"condition": cond, "layer": int(layer), "subsample": j,
                             **dict(zip(FEATURE_NAMES, feats))})
        # full-cloud diagram at the middle probed layer, for an example figure
        mid = layers_seen[len(layers_seen) // 2]
        example_dgms[cond] = compute_vr(arrays[mid], metric=t.metric, maxdim=t.maxdim, thresh=t.thresh)
        print(f"[topology] {cond}: {len(layers_seen)} layers x {t.n_subsamples} subsamples (metric={t.metric})")

    df = pd.DataFrame(rows)
    out = Path(cfg.results_dir) / "summaries" / f"{cfg.name}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    print(f"[topology] saved {out}  {df.shape}")

    mid = layers_seen[len(layers_seen) // 2]
    fig = plot_barcodes(example_dgms, Path(cfg.results_dir) / "figures" / cfg.name / f"barcodes_layer{mid}.png",
                        title=f"{cfg.name}: example barcodes, layer {mid} ({t.metric})")
    print(f"[topology] saved {fig}")


if __name__ == "__main__":
    main()
