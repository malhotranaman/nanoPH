#!/usr/bin/env python
"""Exp 2 CELL-LEVEL figures (LIGHT/CPU, no torch) -- publication redesign.

Uses the shared publication style (phlatent.viz.style): despined axes, Crameri colour maps, Okabe-Ito /
Dark2 objective colours, panel letters. Idempotent + guarded. Writes to results/figures/exp2_cell/.

  effect_forest_main.png  : single-panel top-feature lollipop (column width -> labels stay readable).
  effect_forest_grid.png  : 2x2 per-model forests (appendix, full width).
  shuffle_null.png        : early-shock observed vs checkpoint-order null (dumbbell + null spread).
  objective_energy.png    : cell-level energy distance per pair (dot + 95% CI).
  direction_cosines.png   : per-model objective displacement-cosine heatmaps (diverging, 0-centred).
  debias_contrast.png     : over-powered subsample p vs the conservative cell view.
  leadlag_<model>.png      : [needs *_function.parquet] topology vs function velocity + lead.
  geometric_ablation_<m>.png : [needs *_geometry.parquet] PH velocity vs centroid/variance/pairwise.

    uv run python scripts/run_exp2_cell_figs.py
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from phlatent.analysis.dynamics import run_velocity  # noqa: E402
from phlatent.viz import style as st  # noqa: E402

RES = Path("results")
CELL = RES / "metrics" / "exp2_cell"
OUT = RES / "figures" / "exp2_cell"
MODELS = [("exp2_tinyllama", "TinyLlama-1.1B"), ("exp2_gemma", "Gemma-3-1B"),
          ("exp2_phi3", "Phi-3-mini-3.8B"), ("exp2_mistral", "Mistral-7B")]
DENSE = [("exp2_gemma_dense", "Gemma-3-1B"), ("exp2_phi3_dense", "Phi-3-mini-3.8B"),
         ("exp2_mistral_dense", "Mistral-7B")]
PAIRS = ["helpful-harmless", "helpful-mixed", "harmless-mixed"]
HOM = 1


def _sep(name):
    p = CELL / f"{name}_objective_separation.json"
    return json.loads(p.read_text()) if p.exists() else None


def _headline(name, df):
    j = RES / "metrics" / f"{name}.json"
    if j.exists():
        m = json.loads(j.read_text())
        if "headline_layer" in m:
            return int(m["headline_layer"]), str(m["headline_condition"])
    layers = sorted(int(x) for x in df["layer"].unique())
    conds = list(df["condition"].unique())
    return (layers[-2] if len(layers) >= 2 else layers[-1]), ("harmful" if "harmful" in conds else conds[0])


def _diagram_seq(name, run, cond, layer):
    p = Path("activations/exp2") / name / "diagrams" / f"{run}.pkl"
    if not p.exists():
        return None, None
    with open(p, "rb") as f:
        cache = pickle.load(f)
    steps = sorted({k[0] for k in cache if k[1] == cond and k[2] == layer})
    return steps, [cache[(s, cond, layer)]["full"] for s in steps]


# --- effect-size forests --------------------------------------------------------------------------

def _forest(ax, sp, title):
    """Horizontal lollipop on a tidy frame `sp` with columns feature/hedges_g/g_lo/g_hi (sorted)."""
    y = np.arange(len(sp))
    g = sp["hedges_g"].to_numpy()
    norm = st.diverging_norm(g, vmax=max(2.0, float(np.nanmax(np.abs(g))) if len(g) else 1.0))
    colors = st.DIVERGING(norm(g))
    ax.axvline(0, color="0.55", lw=1.0, zorder=0)
    ax.hlines(y, sp["g_lo"], sp["g_hi"], color="0.78", lw=2.6, zorder=1)          # 95% CI
    ax.hlines(y, 0, g, color=colors, lw=1.6, zorder=2)                              # stem
    ax.scatter(g, y, c=colors, s=58, zorder=3, edgecolor="white", linewidth=0.7)   # dot
    ax.set_yticks(y, sp["feature"], fontsize=9)
    ax.set_xlabel("Hedges' $g$  (95% CI)")
    ax.grid(axis="x", alpha=0.18)
    ax.set_axisbelow(True)
    ax.set_title(title, fontsize=10)
    ax.margins(y=0.04)


def _top(df, name, topk):
    sub = df[df.model == name].copy()
    if sub.empty:
        return None, None
    pair = sub.assign(a=sub.hedges_g.abs()).groupby("pair").a.mean().idxmax()
    sp = sub[sub.pair == pair].assign(a=lambda x: x.hedges_g.abs()).sort_values("a").tail(topk)
    return sp.sort_values("hedges_g"), pair


def fig_effect_forest_main():
    p = CELL / "effect_sizes_long.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    name, disp = "exp2_gemma", "Gemma-3-1B"            # most-separated model -> the headline panel
    if name not in set(d.model):
        name, disp = MODELS[0]
    sp, pair = _top(d, name, 12)
    if sp is None:
        return
    fig, ax = plt.subplots(figsize=(5.4, 4.1))
    _forest(ax, sp, f"{disp}: top features, {pair}")
    st.save(fig, OUT / "effect_forest_main.png")
    print(f"[cell-figs] -> {OUT/'effect_forest_main.png'}")


def fig_effect_forest_grid():
    p = CELL / "effect_sizes_long.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    present = [(n, disp) for n, disp in MODELS if n in set(d.model)]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9))
    for ax, (n, disp) in zip(axes.ravel(), present):
        sp, pair = _top(d, n, 10)
        if sp is not None:
            _forest(ax, sp, f"{disp} ({pair})")
    for ax in axes.ravel()[len(present):]:
        ax.axis("off")
    fig.suptitle("Per-feature cell-level effect sizes (most-separated objective pair)", fontsize=12)
    st.save(fig, OUT / "effect_forest_grid.png")
    print(f"[cell-figs] -> {OUT/'effect_forest_grid.png'}")


# --- early-shock null: dumbbell + null spread -----------------------------------------------------

def fig_shuffle_null():
    """Academic permutation-test view: per (model, objective) the checkpoint-order null distribution of
    the early concentration $C$, with the observed value marked (small-multiple grid)."""
    csv, npz = CELL / "shuffle_null.csv", CELL / "shuffle_null_dist.npz"
    if not csv.exists():
        return
    d = pd.read_csv(csv)
    Z = np.load(npz) if npz.exists() else None
    models = [("exp2_tinyllama_dense", "TinyLlama"), ("exp2_gemma_dense", "Gemma-3-1B"),
              ("exp2_phi3_dense", "Phi-3-mini"), ("exp2_mistral_dense", "Mistral-7B")]
    runs = ["helpful", "harmless", "mixed"]
    fig, axes = plt.subplots(len(models), len(runs), figsize=(9.4, 4.4), sharex=True)
    for i, (mname, mdisp) in enumerate(models):
        for j, run in enumerate(runs):
            ax = axes[i, j]
            ax.grid(False)
            row = d[(d.model == mname) & (d.run == run)]
            key = f"{mname}__{run}"
            if not len(row) or Z is None or key not in Z.files:
                ax.axis("off"); continue
            nd = np.asarray(Z[key], float)
            obs = float(row.obs_concentration.iloc[0]); p = float(row.p.iloc[0])
            c = st.run_color(run)
            ax.hist(nd, bins=28, color=st.NULL_GREY, alpha=0.9, edgecolor="none")
            ax.axvspan(obs, max(float(nd.max()), obs), color=c, alpha=0.08)
            ax.axvline(obs, color=c, lw=2.0)
            sig = r"\,\ast" if p < 0.05 else ""
            ax.text(0.96, 0.86, f"$p{{=}}{p:.3f}{sig}$", transform=ax.transAxes, ha="right", va="top",
                    fontsize=8, color=c)
            ax.set_yticks([]); ax.spines["left"].set_visible(False)
            if i == 0:
                ax.set_title(run, color=c, fontsize=10)
            if j == 0:
                ax.set_ylabel(mdisp, fontsize=9)
            if i == len(models) - 1:
                ax.set_xlabel("early concentration $C$", fontsize=9)
    fig.suptitle("Early shock vs. checkpoint-order permutation null", fontsize=11.5)
    st.save(fig, OUT / "shuffle_null.png")
    print(f"[cell-figs] -> {OUT/'shuffle_null.png'}")


# --- objective separation: energy distances + direction cosines -----------------------------------

def fig_objective_energy():
    seps = [(disp, _sep(n)) for n, disp in MODELS]
    seps = [(disp, s) for disp, s in seps if s]
    if not seps:
        return
    rows = []
    for disp, s in seps:
        for pair in PAIRS:
            pv = s["pairs"].get(pair)
            if pv:
                rows.append((disp, pair, pv["cell_energy_distance"], pv["energy_ci"][0], pv["energy_ci"][1]))
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    y = np.arange(len(rows))[::-1]
    for yi, (disp, pair, e, lo, hi) in zip(y, rows):
        c = st.run_color(pair.split("-")[1])
        ax.plot([max(lo, 0), hi], [yi, yi], color="0.78", lw=2.6, zorder=1)
        ax.scatter(e, yi, s=60, color=c, zorder=3, edgecolor="white", linewidth=0.7)
    ax.set_yticks(y, [f"{disp}  ·  {p}" for disp, p, *_ in rows], fontsize=8.5)
    ax.set_xlabel("cell-level energy distance (standardised, 95% CI)")
    ax.set_title("Objective separation at the cell level", fontsize=11)
    ax.grid(axis="x", alpha=0.18); ax.set_axisbelow(True)
    st.save(fig, OUT / "objective_energy.png")
    print(f"[cell-figs] -> {OUT/'objective_energy.png'}")


def fig_direction_cosines():
    p = CELL / "directions_cosines.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    present = [(n, disp) for n, disp in MODELS if n in set(d.model)]
    objs = ["helpful", "harmless", "mixed"]
    fig, axes = plt.subplots(1, len(present), figsize=(2.7 * len(present) + 1.2, 3.2))
    axes = np.atleast_1d(axes)
    im = None
    for ax, (n, disp) in zip(axes, present):
        M = np.full((3, 3), np.nan)
        for i in range(3):
            M[i, i] = 1.0
            for j in range(i + 1, 3):
                row = d[(d.model == n) & (((d.obj_a == objs[i]) & (d.obj_b == objs[j])) |
                                          ((d.obj_a == objs[j]) & (d.obj_b == objs[i])))]
                if len(row):
                    M[i, j] = M[j, i] = float(row.cosine.iloc[0])
        im = ax.imshow(M, cmap=st.DIVERGING, norm=st.diverging_norm([1.0], vmax=1.0), aspect="equal")
        for i in range(3):
            for j in range(3):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8.5,
                            color="white" if abs(M[i, j]) > 0.6 else "0.1")
        ax.set_xticks(range(3), [o[:4] for o in objs], fontsize=8)
        ax.set_yticks(range(3), [o[:4] for o in objs], fontsize=8)
        ax.set_title(disp, fontsize=9.5)
        ax.grid(False)
    if im is not None:
        fig.colorbar(im, ax=list(axes), shrink=0.7, label="displacement cosine")
    fig.suptitle("Objectives move in a shared direction (high cosine)", fontsize=11)
    st.save(fig, OUT / "direction_cosines.png")
    print(f"[cell-figs] -> {OUT/'direction_cosines.png'}")


def fig_direction_cosines_main():
    """Compact combined cosine heatmap (models x objective-pairs) for the main text."""
    p = CELL / "directions_cosines.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    present = [(n, disp) for n, disp in MODELS if n in set(d.model)]
    M = np.full((len(present), len(PAIRS)), np.nan)
    for i, (n, _) in enumerate(present):
        for j, pair in enumerate(PAIRS):
            a, b = pair.split("-")
            row = d[(d.model == n) & (((d.obj_a == a) & (d.obj_b == b)) |
                                      ((d.obj_a == b) & (d.obj_b == a)))]
            if len(row):
                M[i, j] = float(row.cosine.iloc[0])
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    im = ax.imshow(M, cmap=st.DIVERGING, norm=st.diverging_norm([1.0], vmax=1.0), aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=9,
                        color="white" if abs(M[i, j]) > 0.6 else "0.1")
    ax.set_xticks(range(len(PAIRS)), ["H–S", "H–M", "S–M"], fontsize=9)
    ax.set_yticks(range(len(present)), [disp for _, disp in present], fontsize=8.5)
    ax.set_title("Displacement-direction cosine", fontsize=10)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.85, label="cosine")
    st.save(fig, OUT / "direction_cosines_main.png")
    print(f"[cell-figs] -> {OUT/'direction_cosines_main.png'}")


def fig_debias_contrast():
    rows = []
    for n, disp in MODELS:
        s = _sep(n)
        if not s:
            continue
        for pair, pv in s["pairs"].items():
            rows.append((disp, pair, pv.get("subsample_perm_p_final", np.nan)))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    y = np.arange(len(rows))[::-1]
    for yi, (disp, pair, pp) in zip(y, rows):
        nlp = -np.log10(max(pp, 1e-4))
        ax.plot([0, nlp], [yi, yi], color=st.run_color(pair.split("-")[1]), lw=1.4, zorder=2)
        ax.scatter(nlp, yi, s=46, color=st.run_color(pair.split("-")[1]), zorder=3,
                   edgecolor="white", linewidth=0.6)
    ax.axvline(-np.log10(0.05), ls="--", color="0.4", lw=1.0, label="$p=0.05$")
    ax.set_yticks(y, [f"{disp}  ·  {p}" for disp, p, _ in rows], fontsize=8)
    ax.set_xlabel("subsample-level  $-\\log_{10} p$  (final checkpoint)")
    ax.set_title("Subsample permutation is over-powered;\ncell analysis reports effect sizes instead",
                 fontsize=10.5)
    ax.legend(fontsize=8); ax.grid(axis="x", alpha=0.18); ax.set_axisbelow(True)
    st.save(fig, OUT / "debias_contrast.png")
    print(f"[cell-figs] -> {OUT/'debias_contrast.png'}")


# --- lead-lag and geometric ablation (need the function/geometry pass) ----------------------------

def _peak_step(steps, vel):
    return int(steps[int(np.argmax(vel))]) if len(vel) else None


def fig_leadlag():
    rows = []
    for n, disp in DENSE:
        sp = RES / "summaries" / f"{n}.parquet"
        fp = RES / "summaries" / f"{n}_function.parquet"
        if not (sp.exists() and fp.exists()):
            continue
        df = pd.read_parquet(sp); fn = pd.read_parquet(fp)
        layer, cond = _headline(n, df)
        fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.5), sharey=True)
        for k, (ax, run) in enumerate(zip(axes, ("helpful", "harmless", "mixed"))):
            steps, seq = _diagram_seq(n, run, cond, layer)
            if seq is None or steps is None or len(seq) < 3:
                continue
            vs, topo_v = run_velocity({s: d for s, d in zip(steps, seq)}, HOM)
            fsub = fn[(fn.run == run) & (fn.condition == cond)].sort_values(by="step")
            bs = fsub.step.to_numpy()[1:]; bvel = fsub.behav_velocity.to_numpy()[1:]
            tv = topo_v / (np.max(topo_v) or 1.0); bv = bvel / (np.max(bvel) or 1.0)
            ax.fill_between(vs, tv, 0, color="#7570b3", alpha=0.10, zorder=0)        # subtle fill
            ax.plot(vs, tv, "-o", ms=4, color="#7570b3", label="topology ($H_1$ W.)", zorder=3)
            ax.plot(bs, bv, "-s", ms=4, color=st.INK, label="function (JS)", zorder=3)
            tt, bt = _peak_step(vs, topo_v), _peak_step(bs, bvel)
            if tt is not None and bt is not None:
                ax.axvline(tt, ls="--", color="#7570b3", alpha=0.7, lw=1.1)
                ax.axvline(bt, ls=":", color=st.INK, alpha=0.7, lw=1.1)
                ax.set_title(f"{run}: lead {bt - tt:+d} steps", fontsize=9.5, color=st.run_color(run))
                rows.append({"model": n, "run": run, "topo_peak": tt, "behav_peak": bt, "lead": bt - tt})
            ax.set_xlabel("training step")
            st.panel_label(ax, "abc"[k])
        axes[0].set_ylabel("velocity / max"); axes[0].legend(loc="upper right", fontsize=8)
        fig.suptitle(f"{disp}: representation velocity leads function velocity (dense early window)", fontsize=11)
        st.save(fig, OUT / f"leadlag_{n.replace('exp2_', '')}.png")
        print(f"[cell-figs] -> leadlag_{n.replace('exp2_', '')}.png")
    if rows:
        pd.DataFrame(rows).to_csv(CELL / "leadlag.csv", index=False)


def fig_geometric_ablation():
    for n, disp in DENSE:
        sp = RES / "summaries" / f"{n}.parquet"
        gp = RES / "summaries" / f"{n}_geometry.parquet"
        if not (sp.exists() and gp.exists()):
            continue
        df = pd.read_parquet(sp); geo = pd.read_parquet(gp)
        layer, cond = _headline(n, df)
        steps, seq = _diagram_seq(n, "harmless", cond, layer)
        if seq is None or steps is None or len(seq) < 3:
            continue
        vs, topo_v = run_velocity({s: d for s, d in zip(steps, seq)}, HOM)
        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        ax.fill_between(vs, topo_v / (np.max(topo_v) or 1), 0, color="#7570b3", alpha=0.12, zorder=0)
        ax.plot(vs, topo_v / (np.max(topo_v) or 1), "-o", ms=4, color="#7570b3",
                label="persistent homology ($H_1$ W.)", zorder=3, lw=2.4)
        g = geo[(geo.run == "harmless") & (geo.condition == cond)].sort_values(by="step")
        for col, c, lab in [("total_variance", "#1b9e77", "total variance"),
                            ("mean_pairwise_distance", "#d55e00", "mean pairwise dist."),
                            ("centroid_shift_from_base", "0.55", "centroid shift")]:
            if col in g.columns and len(g) > 1:
                v = np.abs(np.diff(g[col].to_numpy()))
                ax.plot(g.step.to_numpy()[1:], v / (np.max(v) or 1), "--^", ms=4, color=c, label=lab)
        ax.set_xlabel("training step"); ax.set_ylabel("velocity / max")
        ax.set_title(f"{disp}: PH retains signal beyond first/second moments", fontsize=10.5)
        ax.legend(fontsize=8)
        st.save(fig, OUT / f"geometric_ablation_{n.replace('exp2_', '')}.png")
        print(f"[cell-figs] -> geometric_ablation_{n.replace('exp2_', '')}.png")


def main():
    st.use_style()
    OUT.mkdir(parents=True, exist_ok=True)
    fig_effect_forest_main()
    fig_effect_forest_grid()
    fig_shuffle_null()
    fig_objective_energy()
    fig_direction_cosines()
    fig_direction_cosines_main()
    fig_debias_contrast()
    fig_leadlag()
    fig_geometric_ablation()
    print("[cell-figs] done")


if __name__ == "__main__":
    main()
