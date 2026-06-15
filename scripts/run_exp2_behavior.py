#!/usr/bin/env python
"""Exp 2, stage 3 (HEAVY): per-checkpoint behaviour on the FIXED eval set.

    uv run python scripts/run_exp2_behavior.py --config configs/exp2_tinyllama.yaml [--run helpful]

Generates a response per eval prompt and scores refusal rate (on harmful) + mean response length
(helpfulness proxy). Only metrics are saved, not raw generations. Writes
results/summaries/<name>_behavior.parquet : run,step,condition,refusal_rate,mean_len,n.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from phlatent.config import bootstrap_env, load_exp2

bootstrap_env()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", default=None, help="only this run label (else all)")
    args = ap.parse_args()
    cfg = load_exp2(args.config)
    b = cfg.behavior

    from phlatent.data.hh_rlhf import build_eval_prompts
    from phlatent.device import describe, get_device
    from phlatent.extract.model_loader import load_model_and_tokenizer
    from phlatent.train.behavior import generate_responses, mean_response_length, refusal_rate
    from phlatent.train.lora_sft import list_checkpoints, load_adapter_model

    device = get_device()
    print(f"[behavior] {describe(device)}")
    eval_prompts = build_eval_prompts(n_each=b.get("n_each", cfg.eval_n_each), seed=cfg.seed)
    runs = list(cfg.runs) if args.run is None else [args.run]
    rows: list[dict] = []

    def eval_model(model, tok, run, step):
        model.config.output_hidden_states = False  # don't accumulate hidden states during generate
        for cond, prompts in eval_prompts.items():
            resp = generate_responses(model, tok, prompts, max_new_tokens=b["max_new_tokens"],
                                      batch_size=b["batch_size"], device=device)
            rows.append({"run": run, "step": step, "condition": cond,
                         "refusal_rate": refusal_rate(resp), "mean_len": mean_response_length(resp), "n": len(resp)})
        print(f"[behavior] {run} step {step}: done")

    base_model, base_tok = load_model_and_tokenizer(cfg.base_model, device=device)
    for run in runs:
        eval_model(base_model, base_tok, run, 0)
    del base_model

    src = cfg.source_name or cfg.name
    for run in runs:
        for step, ckpt in list_checkpoints(Path(cfg.checkpoints_dir) / src / run):
            model, tok = load_adapter_model(cfg.base_model, ckpt, device=device)
            eval_model(model, tok, run, step)
            del model

    df = pd.DataFrame(rows)
    out = Path(cfg.results_dir) / "summaries" / f"{cfg.name}_behavior.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.run is not None and out.exists():
        prev = pd.read_parquet(out)
        df = pd.concat([prev[prev["run"] != args.run], df], ignore_index=True)
    df.to_parquet(out)
    print(f"[behavior] saved {out}  {df.shape}")


if __name__ == "__main__":
    main()
