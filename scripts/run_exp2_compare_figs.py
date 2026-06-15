#!/usr/bin/env python
"""Exp 2 cross-model comparison FIGURES (LIGHT/CPU, no torch). Built from the SAVED parquets/metrics,
so no model re-runs are needed.

    uv run python scripts/run_exp2_compare_figs.py \
        --names exp2_tinyllama exp2_gemma exp2_phi3 exp2_mistral \
        --tok-names exp2_phi3_tok exp2_mistral_tok

Writes to results/figures/exp2_compare/:
  refusal_trajectories.png : 2x2 facets of refusal rate (harmful eval) over fraction-of-training, three
                             objectives each -> only the instruction-tuned model leaves the noise floor
                             and separates (RQ3 headline: behaviour gated by an aligned start, not scale).
  holm_collapse.png        : Holm-significant *fraction* of landscape comparisons, last-token vs
                             token-level pooling -> the objective signal collapses at the token level.
  objective_ordering.png   : signed final-minus-base change in H0 persistence entropy (each model's
                             headline layer, harmful eval) for the three BASE models, with bootstrap 95%
                             CIs -> alignment SFT *compresses* base-model topology (harmless leading).
                             (Instruction-tuned Phi-3 instead enriches -- reported in the text.)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from phlatent.viz.dynamics_plots import RUN_COLORS  # noqa: E402

RUNS = ["harmless", "mixed", "helpful"]
COND = "harmful"
# display name + starting point (base / instruct), keyed by config name
META = {
    "exp2_tinyllama": ("TinyLlama-1.1B", "base"),
    "exp2_gemma":     ("Gemma-3-1B", "base"),
    "exp2_phi3":      ("Phi-3-mini-3.8B", "instruct"),
    "exp2_mistral":   ("Mistral-7B", "base"),
}
BASE_MODELS = ["exp2_tinyllama", "exp2_gemma", "exp2_mistral"]  # Phi-3 enriches -> excluded from P3


def _summary(res, name):
    p = res / "summaries" / f"{name}.parquet"
    return pd.read_parquet(p) if p.exists() else None


def _behavior(res, name):
    p = res / "summaries" / f"{name}_behavior.parquet"
    return pd.read_parquet(p) if p.exists() else None


def _headline_layer(res, name):
    p = res / "metrics" / f"{name}.json"
    return json.loads(p.read_text()).get("headline_layer") if p.exists() else None


def _holm(res, name):
    """(#Holm-significant, #total) landscape comparisons, or None if absent."""
    p = res / "metrics" / f"{name}_tables" / "permutation.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    return int((df["p_holm"] < 0.05).sum()), int(len(df))


# ---- P1: refusal trajectories (RQ3 headline) ---------------------------------------------------
def fig_refusal(res, names, out):
    ncol = 2
    nrow = int(np.ceil(len(names) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5 * ncol, 3.5 * nrow), sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, name in zip(axes, names):
        disp, start = META.get(name, (name, "?"))
        bdf = _behavior(res, name)
        if bdf is None:
            ax.set_visible(False)
            continue
        d = bdf[bdf.condition == COND]
        smax = d.step.max() or 1
        for run in RUNS:
            r = d[d.run == run].sort_values("step")
            if len(r):
                ax.plot(r.step / smax, r.refusal_rate, "-o", ms=3, color=RUN_COLORS.get(run), label=run)
        ax.axhspan(0.0, 0.03, color="0.6", alpha=0.15)  # ~2-3% noise floor
        ax.set_title(f"{disp} ({start})", fontsize=9)
        ax.set_xlabel("fraction of training")
        ax.set_ylim(-0.02, 0.45)
    for ax in axes[len(names):]:
        ax.set_visible(False)
    axes[0].set_ylabel("refusal rate (harmful prompts)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Refusal over fine-tuning: only the instruction-tuned model moves off the noise floor")
    fig.tight_layout()
    fig.savefig(out / "refusal_trajectories.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  wrote refusal_trajectories.png")


# ---- P2: token-level Holm collapse -------------------------------------------------------------
def fig_holm(res, names, tok_names, out):
    tok_for = {t.replace("_tok", ""): t for t in tok_names}
    labels, last_frac, tok_frac, annot = [], [], [], []
    for name in names:
        h = _holm(res, name)
        if h is None:
            continue
        sig, tot = h
        labels.append(META.get(name, (name, ""))[0])
        last_frac.append(sig / tot)
        th = _holm(res, tok_for[name]) if name in tok_for else None
        if th:
            tok_frac.append(th[0] / th[1])
            annot.append(f"{sig}/{tot}\n$\\to${th[0]}/{th[1]}")
        else:
            tok_frac.append(0.0)
            annot.append(f"{sig}/{tot}\n$\\to$ n/a")
    x = np.arange(len(labels))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(x - w / 2, last_frac, w, color="#3182bd", label="last-token")
    ax.bar(x + w / 2, tok_frac, w, color="#d9b3b3", hatch="//", edgecolor="#8a6d6d", label="token-level")
    for xi, lf, a in zip(x, last_frac, annot):
        ax.text(xi, lf + 0.015, a, ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylim(0, max(last_frac) + 0.12)
    ax.set_ylabel("Holm-significant fraction of comparisons")
    ax.set_title("The objective signature collapses under token-level pooling")
    ax.legend(frameon=False, fontsize=8)
    fig.savefig(out / "holm_collapse.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  wrote holm_collapse.png")


# ---- P3: objective ordering (3 base models) ----------------------------------------------------
def _delta_ci(vals_base, vals_final, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    obs = float(vals_final.mean() - vals_base.mean())
    boots = np.array([
        rng.choice(vals_final, vals_final.size, replace=True).mean()
        - rng.choice(vals_base, vals_base.size, replace=True).mean()
        for _ in range(n_boot)
    ])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return obs, float(lo), float(hi)


def fig_ordering(res, out, feat="h0_persistence_entropy"):
    x = np.arange(len(BASE_MODELS))
    w = 0.26
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for k, run in enumerate(RUNS):
        deltas, elo, ehi = [], [], []
        for name in BASE_MODELS:
            df, L = _summary(res, name), _headline_layer(res, name)
            d = df[(df.run == run) & (df.condition == COND) & (df.layer == L)]
            vb = d[d.step == d.step.min()][feat].to_numpy()
            vf = d[d.step == d.step.max()][feat].to_numpy()
            obs, lo, hi = _delta_ci(vb, vf)
            deltas.append(obs); elo.append(obs - lo); ehi.append(hi - obs)
        ax.bar(x + (k - 1) * w, deltas, w, yerr=[elo, ehi], capsize=2,
               color=RUN_COLORS.get(run), label=run)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x, [META[m][0] for m in BASE_MODELS], fontsize=8)
    ax.set_ylabel(r"$\Delta$ H0 persistence entropy (final $-$ base)")
    ax.set_title("Alignment SFT compresses base-model topology (H0 persistence entropy)")
    ax.legend(frameon=False, fontsize=8, title="objective")
    fig.savefig(out / "objective_ordering.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  wrote objective_ordering.png")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--tok-names", nargs="*", default=[])
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    res = Path(args.results_dir)
    out = Path(args.out) if args.out else res / "figures" / "exp2_compare"
    out.mkdir(parents=True, exist_ok=True)

    for fn in (lambda: fig_refusal(res, args.names, out),
               lambda: fig_holm(res, args.names, args.tok_names, out),
               lambda: fig_ordering(res, out)):
        try:
            fn()
        except Exception as e:  # guard each arm so one failure doesn't abort the rest
            print("  [skip]", type(e).__name__, e)
    print(f"[compare-figs] figures -> {out}")


if __name__ == "__main__":
    main()
