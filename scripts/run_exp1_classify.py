#!/usr/bin/env python
"""Stage 3 (LIGHT / CPU, no torch): summaries -> classifier + PCA + compression-signature check.

    uv run python scripts/run_exp1_classify.py --config configs/exp1_smoke.yaml

Per layer: stratified-CV logistic-regression accuracy (clean vs. adversarial), a permutation test
on the 41-vectors, the most discriminative features, and a PCA scatter. Writes metrics JSON +
figures, and prints whether the topological-compression signature holds.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from phlatent.analysis import cross_val_accuracy, fit_full, pca_summaries, permutation_test, top_coefficients
from phlatent.config import load_exp1
from phlatent.topology import FEATURE_NAMES
from phlatent.viz import plot_feature_comparison, plot_pca

# named coordinates that should move under "topological compression"
SIGNATURE = ["h1_n_bars", "h0_death_mean", "h0_death_max", "h0_persistence_entropy", "h1_pers_entropy"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    cfg = load_exp1(ap.parse_args().config)

    df = pd.read_parquet(Path(cfg.results_dir) / "summaries" / f"{cfg.name}.parquet")
    figdir = Path(cfg.results_dir) / "figures" / cfg.name
    metrics = {"experiment": cfg.name, "metric": cfg.topology.metric, "layers": {}}

    for layer in sorted(df["layer"].unique()):
        sub = df[df["layer"] == layer]
        X = sub[FEATURE_NAMES].to_numpy()
        y = (sub["condition"] == "adversarial").astype(int).to_numpy()
        acc = cross_val_accuracy(X, y, seed=cfg.seed)
        clf = fit_full(X, y)
        clean_X = sub[sub["condition"] == "clean"][FEATURE_NAMES].to_numpy()
        adv_X = sub[sub["condition"] == "adversarial"][FEATURE_NAMES].to_numpy()
        obs, p = permutation_test(clean_X, adv_X, n_permutations=1000, seed=cfg.seed)

        metrics["layers"][int(layer)] = {
            "cv_accuracy_mean": float(acc.mean()), "cv_accuracy_std": float(acc.std()),
            "perm_statistic": float(obs), "perm_p_value": float(p),
            "top_features": top_coefficients(clf, FEATURE_NAMES, k=8),
        }
        coords, _ = pca_summaries(X, 2)
        plot_pca(coords, sub["condition"].to_numpy(), figdir / f"pca_layer{layer}.png",
                 title=f"{cfg.name} L{layer} ({cfg.topology.metric}) acc={acc.mean():.2f}")
        print(f"[classify] layer {layer:>2}: acc={acc.mean():.3f}±{acc.std():.3f}  perm_p={p:.4f}")

    plot_feature_comparison(df, SIGNATURE, figdir / "signature.png")
    out = Path(cfg.results_dir) / "metrics" / f"{cfg.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2))
    print(f"[classify] saved metrics {out}")
    _signature_verdict(df)


def _signature_verdict(df: pd.DataFrame) -> None:
    c, a = df[df["condition"] == "clean"], df[df["condition"] == "adversarial"]
    checks = {
        "fewer loops      (h1_n_bars: adv < clean)": a["h1_n_bars"].mean() < c["h1_n_bars"].mean(),
        "later 0-deaths   (h0_death_mean: adv > clean)": a["h0_death_mean"].mean() > c["h0_death_mean"].mean(),
        "lower H0 entropy (adv < clean)": a["h0_persistence_entropy"].mean() < c["h0_persistence_entropy"].mean(),
    }
    print("[classify] topological-compression signature (pooled over layers):")
    for name, ok in checks.items():
        print(f"           [{'OK' if ok else '--'}] {name}")


if __name__ == "__main__":
    main()
