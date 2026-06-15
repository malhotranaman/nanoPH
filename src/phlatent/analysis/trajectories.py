"""Track barcode summary statistics across training checkpoints (Exp 2). Pure (no torch).

The summaries table is tidy: one row per (run, step, condition, layer, subsample) with the 41
feature columns. These helpers slice it into trajectories for plotting and velocity analysis.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def feature_trajectory(df: pd.DataFrame, feature: str, run: str, condition: str, layer: int):
    """Return ``(steps, mean, std)`` of ``feature`` over training steps for one (run, condition, layer)."""
    sub = df[(df["run"] == run) & (df["condition"] == condition) & (df["layer"] == layer)]
    g = sub.groupby("step")[feature]
    steps = np.array(sorted(sub["step"].unique()))
    return steps, g.mean().reindex(steps).to_numpy(), g.std().reindex(steps).fillna(0.0).to_numpy()


def correlate(df: pd.DataFrame, feature: str, behavior: pd.Series) -> float:
    """Pearson correlation between a per-step topological feature mean and a per-step behavior metric."""
    by_step = df.groupby("step")[feature].mean()
    common = by_step.index.intersection(behavior.index)
    if len(common) < 2:
        return float("nan")
    return float(np.corrcoef(by_step.loc[common], behavior.loc[common])[0, 1])
