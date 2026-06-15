#!/usr/bin/env python
"""Aggregate per-seed grokking lead-lag into mean ± 95% CI across seeds, + a figure. Pure (no torch).

    uv run python scripts/run_grokking_seeds.py --names grokking_main grokking_main_s1 grokking_main_s2 ...

Only seeds that actually grokked (final test acc > 0.9) are included. Writes
results/grokking/grokking_seeds_leadlag.csv and results/figures/grokking/seeds_leadlag.png.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--results_dir", default="results")
    args = ap.parse_args()
    res = Path(args.results_dir) / "grokking"

    rows, used = [], []
    for n in args.names:
        p = res / f"{n}_leadlag.json"
        if not p.exists():
            print(f"[seeds] skip {n} (no leadlag json)")
            continue
        d = json.loads(p.read_text())
        if d.get("final_test_acc", 0) <= 0.9:
            print(f"[seeds] skip {n} (did not grok: final test {d.get('final_test_acc')})")
            continue
        used.append(n)
        for k, v in d["lead_lag"].items():
            rows.append({"seed_run": n, "summary": k, "lead_steps": v["lead_steps"]})

    if not rows:
        print("[seeds] no grokked seeds yet")
        return
    df = pd.DataFrame(rows)
    agg = df.groupby("summary")["lead_steps"].agg(["mean", "std", "count"]).reset_index()
    agg["sem"] = agg["std"] / agg["count"] ** 0.5
    agg["ci95"] = 1.96 * agg["sem"]
    agg.to_csv(res / "grokking_seeds_leadlag.csv", index=False)
    print(f"[seeds] {len(used)} grokked seeds: {used}")
    print(agg.round(0).to_string(index=False))

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(agg["summary"], agg["mean"], xerr=agg["ci95"].fillna(0),
            color=["#2c7fb8" if m >= 0 else "#d95f0e" for m in agg["mean"]], capsize=3)
    ax.axvline(0, color="black")
    ax.set_xlabel("lead vs test-acc jump (steps)   [>0 = leads, <0 = lags]")
    ax.set_title(f"Grokking topological lead/lag (mean ± 95% CI, {len(used)} seeds)")
    figdir = Path(args.results_dir) / "figures" / "grokking"
    figdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figdir / "seeds_leadlag.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"[seeds] saved {res / 'grokking_seeds_leadlag.csv'} and figures/grokking/seeds_leadlag.png")


if __name__ == "__main__":
    main()
