#!/usr/bin/env python
"""Exp 2, stage 1 (HEAVY): LoRA fine-tune the three runs (helpful / harmless / mixed).

    uv run python scripts/run_exp2_finetune.py --config configs/exp2_tinyllama.yaml [--run helpful]

Each run saves a checkpoint every save_steps under checkpoints_dir/<name>/<run>/checkpoint-*.
MPS training of a ~1B model is slow; run in the background, one --run at a time (no concurrent
MPS jobs). Time the smoke run first and extrapolate for the most accurate long-run estimates.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from phlatent.config import bootstrap_env, load_exp2

bootstrap_env()  # MUST precede any torch import


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", default=None, help="only this run label (else all)")
    args = ap.parse_args()
    cfg = load_exp2(args.config)

    from phlatent.train.lora_sft import train_run

    runs = cfg.runs if args.run is None else {args.run: cfg.runs[args.run]}
    t = cfg.train
    for run_label, subset in runs.items():
        out_dir = Path(cfg.checkpoints_dir) / cfg.name / run_label
        print(f"[finetune] {cfg.name} run={run_label} subset={subset} -> {out_dir}")
        train_run(
            cfg.base_model, subset, str(out_dir),
            n_train=t.n_train, max_steps=t.max_steps, save_steps=t.save_steps,
            batch_size=t.batch_size, grad_accum=t.grad_accum, lr=float(t.learning_rate),
            max_length=t.max_length, lora=t.lora, seed=cfg.seed, dtype=t.dtype,
        )


if __name__ == "__main__":
    main()
