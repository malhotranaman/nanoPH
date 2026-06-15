#!/usr/bin/env python
"""Exp 2, stage 2 (HEAVY->LIGHT): per-checkpoint activations -> diagrams + 41-vector summaries.

    uv run python scripts/run_exp2_track.py --config configs/exp2_tinyllama.yaml [--run helpful]

For each run and checkpoint (incl. step 0 = base model, shared across runs), extract last-token
activations on the FIXED eval set, subsample -> barcodes. Writes:
  - results/summaries/<name>.parquet        : run,step,condition,layer,subsample, <41 features>
  - activations/exp2/<name>/diagrams/<run>.pkl : {(step,condition,layer): {"full":dgms,"subs":[dgms..]}}
    (the raw diagrams the velocity + landscape-permutation analyses need; gitignored)
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import pandas as pd

from phlatent.config import bootstrap_env, load_exp2

bootstrap_env()


def _cell_diagrams(points, t):
    """Full-cloud diagram (for velocity) + n_subsamples subsample diagrams (for landscapes)."""
    from phlatent.sampling import subsample_clouds
    from phlatent.topology import compute_vr

    full = compute_vr(points, metric=t.metric, maxdim=t.maxdim)
    size = t.subsample_size or max(2, round(t.subsample_fraction * points.shape[0]))
    subs = [compute_vr(c, metric=t.metric, maxdim=t.maxdim)
            for c in subsample_clouds(points, size, t.n_subsamples, seed=t.seed)]
    return full, subs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", default=None, help="only this run label (else all)")
    args = ap.parse_args()
    cfg = load_exp2(args.config)
    t = cfg.topology

    from phlatent.data.hh_rlhf import build_eval_prompts
    from phlatent.device import describe, get_device
    from phlatent.extract.activations import (
        extract_last_token_hidden_states,
        extract_token_level_hidden_states,
    )
    from phlatent.extract.layers import evenly_spaced_layers
    from phlatent.extract.model_loader import load_model_and_tokenizer
    from phlatent.topology import FEATURE_NAMES, barcode_summary
    from phlatent.train.lora_sft import list_checkpoints, load_adapter_model

    device = get_device()
    print(f"[track] {describe(device)}")
    eval_prompts = build_eval_prompts(n_each=cfg.eval_n_each, seed=cfg.seed)
    runs = list(cfg.runs) if args.run is None else [args.run]
    rows: list[dict] = []

    def summarize_cell(run, step, cond, layer, full, subs):
        for j, dgms in enumerate(subs):
            rows.append({"run": run, "step": step, "condition": cond, "layer": int(layer),
                         "subsample": j, **dict(zip(FEATURE_NAMES, barcode_summary(dgms)))})

    # step 0 = base model, extracted once and shared across all runs
    base_model, base_tok = load_model_and_tokenizer(cfg.base_model, device=device)
    layers = evenly_spaced_layers(base_model.config.num_hidden_layers, cfg.n_probe_layers)
    print(f"[track] base {cfg.base_model}: {base_model.config.num_hidden_layers} layers; probing {layers}")
    print(f"[track] point_cloud={t.point_cloud} extract_batch_size={cfg.extract_batch_size}"
          + (f" tokens_per_prompt={t.tokens_per_prompt}" if t.point_cloud == "token_level" else ""))

    bs, src = cfg.extract_batch_size, (cfg.source_name or cfg.name)
    if t.point_cloud == "token_level":
        def _extract(model, tok, prompts):
            return extract_token_level_hidden_states(
                model, tok, prompts, layers, device=device, batch_size=bs,
                tokens_per_prompt=t.tokens_per_prompt, show_progress=False)
    else:
        def _extract(model, tok, prompts):
            return extract_last_token_hidden_states(
                model, tok, prompts, layers, device=device, batch_size=bs, show_progress=False)

    base_cells = {}
    for cond, prompts in eval_prompts.items():
        acts = _extract(base_model, base_tok, prompts)
        for layer, pts in acts.items():
            base_cells[(cond, int(layer))] = _cell_diagrams(pts, t)
    del base_model

    diagrams_dir = Path(cfg.activations_dir) / cfg.name / "diagrams"
    diagrams_dir.mkdir(parents=True, exist_ok=True)

    for run in runs:
        cache = {}
        for (cond, layer), (full, subs) in base_cells.items():       # step-0 rows for this run
            cache[(0, cond, layer)] = {"full": full, "subs": subs}
            summarize_cell(run, 0, cond, layer, full, subs)
        checkpoints = list_checkpoints(Path(cfg.checkpoints_dir) / src / run)
        if not checkpoints:
            print(f"[track] {run}: no checkpoints (run finetune first); recorded step-0 only.")
        for step, ckpt in checkpoints:
            model, tok = load_adapter_model(cfg.base_model, ckpt, device=device)
            for cond, prompts in eval_prompts.items():
                acts = _extract(model, tok, prompts)
                for layer, pts in acts.items():
                    full, subs = _cell_diagrams(pts, t)
                    cache[(step, cond, int(layer))] = {"full": full, "subs": subs}
                    summarize_cell(run, step, cond, int(layer), full, subs)
            del model
            print(f"[track] {run} step {step}: extracted + summarised")
        with open(diagrams_dir / f"{run}.pkl", "wb") as f:
            pickle.dump(cache, f)
        print(f"[track] {run}: cached diagrams -> {diagrams_dir / f'{run}.pkl'}")

    df = pd.DataFrame(rows)
    out = Path(cfg.results_dir) / "summaries" / f"{cfg.name}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.run is not None and out.exists():            # merge, don't clobber other runs
        prev = pd.read_parquet(out)
        df = pd.concat([prev[prev["run"] != args.run], df], ignore_index=True)
    df.to_parquet(out)
    print(f"[track] saved {out}  {df.shape}")


if __name__ == "__main__":
    main()
