#!/usr/bin/env python
"""Exp 2 FUNCTION-DISTANCE pass (HEAVY; forward-only over SAVED checkpoints -- no retraining).

A behavioural-change signal commensurable with the topological trajectory: at each checkpoint we take
the model's next-token distribution at the decision token over the FIXED eval set and measure how far
the function has moved. Per (run, step, condition) we record
  * kl_from_base  = mean_x KL( P_t(.|x) || P_0(.|x) )        (functional distance from the base model)
  * js_from_base  = mean_x JS( P_t || P_0 )                  (bounded companion)
  * behav_velocity= mean_x JS( P_t || P_{t-1} )              (a behavioural velocity vs topological velocity)
and, from the SAME forward pass, non-topological geometric baselines on the last-token cloud
(total variance, mean pairwise distance, centroid shift from base) so PH can be benchmarked against
first/second moments. Per-prompt values are also saved so the lead-lag analysis can bootstrap prompts.

    uv run python scripts/run_exp2_function.py --config configs/exp2_gemma_dense.yaml [--run helpful]

Writes results/summaries/<name>_function.parquet, <name>_function_perprompt.parquet, <name>_geometry.parquet.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from phlatent.config import bootstrap_env, load_exp2

bootstrap_env()  # MUST precede any torch import


def _merge(out: Path, df: pd.DataFrame, run) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    final = df
    if run is not None and out.exists():
        prev = pd.read_parquet(out)
        final = pd.concat([prev[prev["run"] != run], df], ignore_index=True)
    final.to_parquet(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", default=None, help="only this run label (else all)")
    ap.add_argument("--layer", type=int, default=None, help="geometry layer (default: second-to-last probe)")
    ap.add_argument("--max-length", type=int, default=128, help="match the topology extraction (128)")
    args = ap.parse_args()
    cfg = load_exp2(args.config)

    from phlatent.analysis import baselines, divergence
    from phlatent.data.hh_rlhf import build_eval_prompts
    from phlatent.device import describe, get_device
    from phlatent.extract.layers import evenly_spaced_layers
    from phlatent.extract.logits import final_token_distributions_and_clouds
    from phlatent.extract.model_loader import load_model_and_tokenizer
    from phlatent.train.lora_sft import list_checkpoints, load_adapter_model

    device = get_device()
    print(f"[function] {describe(device)}")
    eval_prompts = build_eval_prompts(n_each=cfg.eval_n_each, seed=cfg.seed)
    runs = list(cfg.runs) if args.run is None else [args.run]
    bs, mx = cfg.extract_batch_size, args.max_length

    base_model, base_tok = load_model_and_tokenizer(cfg.base_model, device=device)
    layers = evenly_spaced_layers(base_model.config.num_hidden_layers, cfg.n_probe_layers)
    geo_layer = args.layer if args.layer is not None else (layers[-2] if len(layers) >= 2 else layers[-1])
    print(f"[function] geometry layer={geo_layer}; conditions={list(eval_prompts)}")

    # base (step 0, shared across runs): reference distributions, centroids, geometry
    base_probs, base_cloud, base_centroid = {}, {}, {}
    for cond, prompts in eval_prompts.items():
        probs, clouds = final_token_distributions_and_clouds(
            base_model, base_tok, prompts, [geo_layer], device=device, batch_size=bs, max_length=mx)
        base_probs[cond] = probs
        base_cloud[cond] = clouds[geo_layer]
        base_centroid[cond] = baselines.centroid(clouds[geo_layer])
    del base_model

    fn_rows, geo_rows, pp_rows = [], [], []

    def record(run, step, cond, probs, cloud, prev):
        kl = divergence.kl(probs, base_probs[cond])
        jsb = divergence.js(probs, base_probs[cond])
        vel = divergence.js(probs, prev)
        fn_rows.append({"run": run, "step": int(step), "condition": cond,
                        "kl_from_base": float(kl.mean()), "kl_std": float(kl.std()),
                        "js_from_base": float(jsb.mean()), "behav_velocity": float(vel.mean()),
                        "behav_velocity_std": float(vel.std()), "n": int(kl.size)})
        for i in range(kl.size):
            pp_rows.append({"run": run, "step": int(step), "condition": cond, "prompt_idx": i,
                            "kl_from_base": float(kl[i]), "js_from_base": float(jsb[i]),
                            "behav_velocity": float(vel[i])})
        g = baselines.geometry_summary(cloud, base_centroid[cond])
        geo_rows.append({"run": run, "step": int(step), "condition": cond, "layer": int(geo_layer), **g})

    src = cfg.source_name or cfg.name
    for run in runs:
        for cond in eval_prompts:                              # step 0 = base (kl=js=vel=0)
            record(run, 0, cond, base_probs[cond], base_cloud[cond], base_probs[cond])
        prev = {cond: base_probs[cond] for cond in eval_prompts}
        ckpts = list_checkpoints(Path(cfg.checkpoints_dir) / src / run)
        if not ckpts:
            print(f"[function] {run}: no checkpoints; recorded step-0 only.")
        for step, ckpt in ckpts:
            model, tok = load_adapter_model(cfg.base_model, ckpt, device=device)
            for cond, prompts in eval_prompts.items():
                probs, clouds = final_token_distributions_and_clouds(
                    model, tok, prompts, [geo_layer], device=device, batch_size=bs, max_length=mx)
                record(run, step, cond, probs, clouds[geo_layer], prev[cond])
                prev[cond] = probs
            del model
            print(f"[function] {run} step {step}: KL/JS + geometry recorded")

    res = Path(cfg.results_dir) / "summaries"
    _merge(res / f"{cfg.name}_function.parquet", pd.DataFrame(fn_rows), args.run)
    _merge(res / f"{cfg.name}_function_perprompt.parquet", pd.DataFrame(pp_rows), args.run)
    _merge(res / f"{cfg.name}_geometry.parquet", pd.DataFrame(geo_rows), args.run)
    print(f"[function] saved {cfg.name}_function / _function_perprompt / _geometry parquets -> {res}")


if __name__ == "__main__":
    main()
