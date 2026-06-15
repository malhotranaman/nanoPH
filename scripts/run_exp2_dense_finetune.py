#!/usr/bin/env python
"""Exp 2 DENSE, stage 1 (HEAVY): early-window LoRA SFT with dense checkpoints + early stop.

    uv run python scripts/run_exp2_dense_finetune.py --config configs/exp2_tinyllama_dense.yaml [--run helpful]

Saves a checkpoint every ``train.save_steps`` and halts at ``train.stop_at`` (keeping max_steps for the
LR schedule), under checkpoints_dir/<name>/<run>/checkpoint-*. One --run at a time; no concurrent MPS.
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
    t = cfg.train
    if t.stop_at is None:
        raise SystemExit("dense finetune needs train.stop_at in the config (the early-window cutoff)")

    from phlatent.train.dense_finetune import train_run_dense

    runs = cfg.runs if args.run is None else {args.run: cfg.runs[args.run]}
    for run_label, subset in runs.items():
        out_dir = Path(cfg.checkpoints_dir) / cfg.name / run_label
        print(f"[dense-finetune] {cfg.name} run={run_label} subset={subset} -> {out_dir}")
        train_run_dense(
            cfg.base_model, subset, str(out_dir),
            n_train=t.n_train, max_steps=t.max_steps, save_steps=t.save_steps, stop_at=t.stop_at,
            batch_size=t.batch_size, grad_accum=t.grad_accum, lr=float(t.learning_rate),
            max_length=t.max_length, lora=t.lora, seed=cfg.seed, dtype=t.dtype,
        )


if __name__ == "__main__":
    main()
