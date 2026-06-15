#!/usr/bin/env python
"""Exp 2: cross-model comparison tables (e.g. TinyLlama vs Gemma). Pure (no torch).

    uv run python scripts/run_exp2_compare.py --names exp2_tinyllama exp2_gemma

Reads each model's results/metrics/<name>.json + <name>_tables/*.csv and writes a combined
results/metrics/exp2_compare.{csv,md} summarising, per (model, run): headline layer, number of
significant run-differences (Holm), mean H1 Wasserstein velocity, and the topological-vs-behavioural
change steps (lead/lag).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


START = {"exp2_tinyllama": "base", "exp2_gemma": "base", "exp2_phi3": "instruct", "exp2_mistral": "base"}


def _holm_counts(tab_dir: Path):
    """(#Holm-significant, #total) landscape comparisons from a model's permutation.csv."""
    p = tab_dir / "permutation.csv"
    if not p.exists():
        return None, None
    d = pd.read_csv(p)
    return int((d["p_holm"] < 0.05).sum()), int(len(d))


def _to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--results_dir", default="results")
    args = ap.parse_args()
    res = Path(args.results_dir)

    rows = []
    for name in args.names:
        mj = res / "metrics" / f"{name}.json"
        if not mj.exists():
            print(f"[compare] skip {name} (no metrics json)")
            continue
        m = json.loads(mj.read_text())
        tab = res / "metrics" / f"{name}_tables"
        vel = pd.read_csv(tab / "velocity.csv") if (tab / "velocity.csv").exists() else pd.DataFrame()
        ta = pd.read_csv(tab / "temporal_alignment.csv") if (tab / "temporal_alignment.csv").exists() else pd.DataFrame()
        holm_sig, holm_total = _holm_counts(tab)
        tok_sig, tok_total = _holm_counts(res / "metrics" / f"{name}_tok_tables")
        for run in m.get("runs", []):
            row = {"model": name, "run": run, "start": START.get(name, "base"),
                   "headline_layer": m.get("headline_layer"),
                   "n_sig_holm": m.get("n_significant_holm", "NA"),
                   "holm_total": holm_total,
                   "holm_frac": round(holm_sig / holm_total, 3) if holm_total else None,
                   "tok_n_sig": tok_sig, "tok_total": tok_total}
            if not vel.empty:
                vr = vel[(vel["run"] == run) & (vel["hom_deg"] == 1)]
                row["mean_velocity_H1"] = round(float(vr["velocity"].mean()), 4) if len(vr) else None
            if not ta.empty and (ta["run"] == run).any():
                t = ta[ta["run"] == run].iloc[0]
                row["topo_change_step"] = t["topo_change_step"]
                row["behavior_change_step"] = t["behavior_change_step"]
                row["lead_lag_steps"] = t["lead_lag_steps"]
            rows.append(row)

    df = pd.DataFrame(rows)
    (res / "metrics").mkdir(parents=True, exist_ok=True)
    df.to_csv(res / "metrics" / "exp2_compare.csv", index=False)
    (res / "metrics" / "exp2_compare.md").write_text("# Exp 2 cross-model comparison\n\n" + _to_md(df) + "\n")
    print(f"[compare] saved results/metrics/exp2_compare.{{csv,md}}\n")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
