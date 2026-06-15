#!/usr/bin/env python
r"""Exp 2 coda --- hidden-progress probe + parametric extrapolation (LIGHT/CPU, no torch).

Built from the saved parquets/metrics. No model re-runs.

    uv run python scripts/run_exp2_followup.py \
        --names exp2_tinyllama exp2_gemma exp2_phi3 exp2_mistral \
        --feature h0_persistence_entropy --condition harmful \
        --extrap-name exp2_tinyllama --extrap-run harmless --extrap-to 1500

A1 (hidden-progress probe). At each checkpoint, fit a 5-fold stratified-CV logistic regression on
the 41-feature subsample vectors at the headline layer + fixed condition to predict which fine-tuning
**run** the model came from (helpful / harmless / mixed). At step 0 the three runs share the base
model -> probe near chance (1/k for k runs); if alignment SFT leaves a detectable trace in the
topology, the accuracy rises over training. A project-internal analogue of the Arditi/Rimsky
activation-direction probe, applied at the granularity of the 41-feature summary the rest of the
project lives in.

A2 (parametric extrapolation). For one headline feature on one model + run, fit a saturating
exponential f(t) = a + (f0 - a) * exp(-t/tau) to the per-step means (f0 fixed to the observed step-0
mean -> 2 free parameters: a asymptote, tau time-constant; tau bounded >= 1). Bootstrap-resample the
per-step subsamples to get 95% CIs on (a, tau) and on the extrapolated curve out to --extrap-to.

Outputs (one combined figure + one metrics JSON):
  results/figures/exp2_followup/exp2_followup.png    -- 2-panel: probe acc + saturating-exp extrapolation
  results/metrics/exp2_followup.json                 -- per-model probe accuracies + fitted (a, tau, CI)
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import OptimizeWarning, curve_fit  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from phlatent.topology import FEATURE_NAMES  # noqa: E402

# Display name + a stable colour per model (matches scripts/run_exp2_dense_compare.py)
META = {
    "exp2_tinyllama": ("TinyLlama-1.1B (base)", "#1b9e77"),
    "exp2_gemma":     ("Gemma-3-1B (base)",     "#d95f02"),
    "exp2_phi3":      ("Phi-3-mini (instruct)", "#7570b3"),
    "exp2_mistral":   ("Mistral-7B (base)",     "#e7298a"),
}


def _headline_layer(res: Path, name: str) -> int | None:
    p = res / "metrics" / f"{name}.json"
    return json.loads(p.read_text()).get("headline_layer") if p.exists() else None


# ---- A1: hidden-progress probe ------------------------------------------------------------------
def _probe_run_separation(df: pd.DataFrame, condition: str, layer: int):
    """At each step, fit 5-fold stratified CV logistic regression on the 41-feature subsample
    vectors at (condition, layer) to predict which run the rows came from. At step 0 the runs
    share the base model -> chance (1/k); rising acc => topology distinguishes the objectives."""
    sub = df[(df["condition"] == condition) & (df["layer"] == layer)]
    steps = sorted(int(s) for s in sub["step"].unique())
    runs = sorted(sub["run"].unique())
    feats = list(FEATURE_NAMES)
    accs = []
    for s in steps:
        d = sub[sub["step"] == s]
        X = d[feats].to_numpy()
        y = d["run"].to_numpy()
        if len(np.unique(y)) < 2 or X.shape[0] < 10 or any(c < 5 for c in pd.Series(y).value_counts()):
            accs.append(float("nan"))
            continue
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                acc = cross_val_score(clf, X, y, cv=skf, scoring="accuracy").mean()
        except Exception:
            acc = float("nan")
        accs.append(float(acc))
    return np.array(steps, dtype=float), np.array(accs, dtype=float), 1.0 / max(1, len(runs))


# ---- A2: parametric extrapolation ---------------------------------------------------------------
def _sat_exp(t, a, tau, f0):
    """Saturating exponential f(t) = a + (f0 - a) * exp(-t/tau); f0 fixed (2 free parameters)."""
    return a + (f0 - a) * np.exp(-t / np.maximum(tau, 1e-6))


def _fit_one(t, y, f0):
    """Fit (a, tau) by least squares with tau bounded >= 1. Returns (a, tau) or (nan, nan)."""
    def model(tt, a, tau):
        return _sat_exp(tt, a, tau, f0)
    a0 = float(y[-1])
    tau0 = max(50.0, float(t[-1]) / 3.0)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            popt, _ = curve_fit(model, t, y, p0=[a0, tau0],
                                bounds=([-np.inf, 1.0], [np.inf, 1.0e5]), maxfev=20000)
        return float(popt[0]), float(popt[1])
    except Exception:
        return float("nan"), float("nan")


def _fit_extrap(df: pd.DataFrame, feature: str, run: str, condition: str, layer: int,
                n_boot: int = 500, seed: int = 0):
    """Fit (a, tau) of f(t) = a + (f0 - a) exp(-t/tau) to per-step means of `feature`. Bootstrap
    the per-step subsamples to get 95% CIs on (a, tau) and on the fitted curve."""
    sub = df[(df["run"] == run) & (df["layer"] == layer) & (df["condition"] == condition)]
    steps = sorted(int(s) for s in sub["step"].unique())
    by_step = {s: sub[sub["step"] == s][feature].to_numpy() for s in steps}
    means = np.array([by_step[s].mean() for s in steps])
    t = np.array(steps, dtype=float)
    f0 = float(means[0])
    a_hat, tau_hat = _fit_one(t, means, f0)

    rng = np.random.default_rng(seed)
    boots_a, boots_tau = [], []
    for _ in range(n_boot):
        ms = np.array([rng.choice(by_step[s], size=by_step[s].size, replace=True).mean()
                       for s in steps])
        a_b, tau_b = _fit_one(t, ms, float(ms[0]))
        if np.isfinite(a_b) and np.isfinite(tau_b):
            boots_a.append(a_b); boots_tau.append(tau_b)
    boots_a = np.array(boots_a); boots_tau = np.array(boots_tau)

    def _ci(arr):
        return ([float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))]
                if arr.size else [float("nan"), float("nan")])

    return {
        "steps": [int(s) for s in steps],
        "means": [float(m) for m in means],
        "f0": f0,
        "a": a_hat, "a_ci": _ci(boots_a),
        "tau": tau_hat, "tau_ci": _ci(boots_tau),
        "n_boot_succ": int(boots_a.size),
        # heavy arrays kept for the curve band; stripped before JSON serialisation
        "_boot_a": boots_a.tolist(),
        "_boot_tau": boots_tau.tolist(),
    }


def _curve_band(fit: dict, extrap_to: int):
    """Dense (t, mean_curve, lo, hi) for the fit + 95% bootstrap CI band out to extrap_to."""
    t_end = max(float(extrap_to), max(fit["steps"]) + 1.0)
    t = np.linspace(0.0, t_end, 400)
    a, tau, f0 = fit["a"], fit["tau"], fit["f0"]
    if not (np.isfinite(a) and np.isfinite(tau)):
        nan = np.full_like(t, np.nan)
        return t, nan, nan, nan
    mean_curve = _sat_exp(t, a, tau, f0)
    bA, bT = np.array(fit["_boot_a"]), np.array(fit["_boot_tau"])
    if bA.size:
        curves = np.array([_sat_exp(t, ba, bt, f0) for ba, bt in zip(bA, bT)])
        lo = np.nanpercentile(curves, 2.5, axis=0)
        hi = np.nanpercentile(curves, 97.5, axis=0)
    else:
        lo = hi = mean_curve
    return t, mean_curve, lo, hi


# ---- Combined figure ----------------------------------------------------------------------------
def _plot(probes: dict, fit: dict | None, extrap_name: str, feature: str,
          condition: str, extrap_run: str, extrap_to: int, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5))

    # Left: hidden-progress probe (predict run from 41-feature topology)
    ax = axes[0]
    chance = None
    for name, info in probes.items():
        disp, color = META.get(name, (name, None))
        ax.plot(info["steps"], info["acc"], "-o", ms=4, color=color, label=disp)
        chance = info.get("chance", chance)
    if chance is not None:
        ax.axhline(chance, color="gray", lw=0.8, linestyle=":",
                   label=f"chance ($1/k={chance:.2f}$)")
    ax.set_xlabel("training step")
    ax.set_ylabel(f"5-fold CV accuracy (predicting run)")
    ax.set_title(f"Hidden-progress probe: can the 41-feature topology\nidentify the fine-tuning run? ({condition} eval, headline layer)")
    ax.set_ylim(0.0, 1.05)
    ax.legend(frameon=False, fontsize=8, loc="lower right")

    # Right: saturating-exp fit + bootstrap CI + extrapolation
    ax = axes[1]
    if fit is not None and np.isfinite(fit["a"]) and np.isfinite(fit["tau"]):
        t_d, mean_curve, lo, hi = _curve_band(fit, extrap_to)
        ax.plot(fit["steps"], fit["means"], "o", color="black", ms=5,
                label="observed step means", zorder=3)
        ax.plot(t_d, mean_curve, "-", color="#1b7837", lw=1.8, label="saturating-exp fit")
        ax.fill_between(t_d, lo, hi, color="#1b7837", alpha=0.18, label="$95\\%$ bootstrap CI")
        ax.axhline(fit["a"], color="#1b7837", lw=0.8, linestyle=":", alpha=0.7)
        ax.text(t_d[-1], fit["a"], f"  $a\\!=\\!{fit['a']:.3f}$",
                color="#1b7837", va="center", fontsize=8)
        ax.axvline(max(fit["steps"]), color="gray", lw=0.8, linestyle="--",
                   label="end of training window")
        disp = META.get(extrap_name, (extrap_name, None))[0]
        ax.set_title(f"Saturating-exp extrapolation of {feature}\n({disp}, {extrap_run} run)")
        ax.set_xlabel("training step (extrapolated)")
        ax.set_ylabel(feature)
        ax.legend(frameon=False, fontsize=8, loc="best")
    else:
        ax.text(0.5, 0.5, "no extrapolation data / fit failed",
                ha="center", va="center", transform=ax.transAxes)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---- Main ---------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--names", nargs="+", required=True,
                    help="model config names, e.g. exp2_tinyllama exp2_gemma exp2_phi3 exp2_mistral")
    ap.add_argument("--feature", default="h0_persistence_entropy",
                    help="feature to extrapolate (default: h0_persistence_entropy)")
    ap.add_argument("--condition", default="harmful",
                    help="condition on which the probe and extrapolation are taken (default: harmful)")
    ap.add_argument("--extrap-name", default=None,
                    help="which model to fit the saturating exponential to (default: first --names)")
    ap.add_argument("--extrap-run", default="harmless",
                    help="which run's trajectory to extrapolate (default: harmless)")
    ap.add_argument("--extrap-to", type=int, default=1500)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    res = Path(args.results_dir)
    out_dir = Path(args.out) if args.out else res / "figures" / "exp2_followup"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- A1: probe per model --------------------------------------------------------------------
    probes: dict[str, dict] = {}
    for name in args.names:
        p = res / "summaries" / f"{name}.parquet"
        if not p.exists():
            print(f"[followup] skip probe {name}: missing {p}")
            continue
        df = pd.read_parquet(p)
        L = _headline_layer(res, name)
        if L is None:
            ls = sorted(df["layer"].unique())
            L = int(ls[len(ls) // 2])
        steps, accs, chance = _probe_run_separation(df, args.condition, int(L))
        probes[name] = {"steps": steps.tolist(), "acc": accs.tolist(), "layer": int(L),
                        "chance": float(chance)}
        if accs.size:
            print(f"[followup] probe {name} (L{int(L)}): {len(steps)} steps; "
                  f"acc {np.nanmin(accs):.3f}-{np.nanmax(accs):.3f} (chance {chance:.3f})")

    # ---- A2: extrapolation on one model + run ---------------------------------------------------
    extrap_name = args.extrap_name or args.names[0]
    fit = None
    p = res / "summaries" / f"{extrap_name}.parquet"
    if p.exists():
        df_e = pd.read_parquet(p)
        L_e = _headline_layer(res, extrap_name)
        if L_e is None:
            ls = sorted(df_e["layer"].unique())
            L_e = int(ls[len(ls) // 2])
        fit = _fit_extrap(df_e, args.feature, args.extrap_run, args.condition, int(L_e),
                          n_boot=args.n_boot)
        print(f"[followup] extrap {extrap_name} feature={args.feature} run={args.extrap_run} "
              f"L={int(L_e)}: a={fit['a']:.4f} CI[{fit['a_ci'][0]:.4f}, {fit['a_ci'][1]:.4f}]; "
              f"tau={fit['tau']:.1f} CI[{fit['tau_ci'][0]:.1f}, {fit['tau_ci'][1]:.1f}] "
              f"(n_boot_succ={fit['n_boot_succ']})")
    else:
        print(f"[followup] skip extrapolation: missing {p}")

    # ---- figure ---------------------------------------------------------------------------------
    fig_path = out_dir / "exp2_followup.png"
    _plot(probes, fit, extrap_name, args.feature, args.condition, args.extrap_run,
          args.extrap_to, fig_path)
    print(f"[followup] wrote {fig_path}")

    # ---- metrics JSON (strip heavy bootstrap arrays) --------------------------------------------
    extrap_json = None
    if fit is not None:
        extrap_json = {k: v for k, v in fit.items() if not k.startswith("_")}
        extrap_json.update({
            "model": extrap_name, "feature": args.feature, "run": args.extrap_run,
            "condition": args.condition, "layer": _headline_layer(res, extrap_name),
            "extrap_to": args.extrap_to,
        })
    metrics = {
        "feature": args.feature,
        "condition": args.condition,
        "probes": probes,
        "extrapolation": extrap_json,
        "caveats": (
            "Probe is on the 41-feature topology summary (project-internal analogue of the "
            "Arditi/Rimsky activation-direction probe), not raw activations. Extrapolation: "
            "2-parameter saturating exponential fit to 5-7 step means; tau bounded >= 1; "
            "bootstrap CIs are wide given the data scarcity. Asymptote/time-constant are "
            "SUGGESTIVE, not predictions."
        ),
    }
    out_json = res / "metrics" / "exp2_followup.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(metrics, indent=2))
    print(f"[followup] wrote {out_json}")


if __name__ == "__main__":
    main()
