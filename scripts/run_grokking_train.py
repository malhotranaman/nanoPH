#!/usr/bin/env python
"""Grokking stage 1 (HEAVY): train the modular-addition transformer; dense-checkpoint embeddings + acc.

    uv run python scripts/run_grokking_train.py --config configs/grokking_main.yaml
    uv run python scripts/run_grokking_train.py --config configs/grokking_main.yaml --label-perm  # ablation
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from phlatent.config import bootstrap_env

bootstrap_env()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--label-perm", action="store_true", help="permute labels (memorization control)")
    ap.add_argument("--name", default=None, help="override run name")
    ap.add_argument("--no-weight-decay", action="store_true", help="grok-vs-no-grok ablation")
    ap.add_argument("--seed", type=int, default=None, help="override seed (and suffix the run name _s<seed>)")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.seed is not None:
        cfg["seed"] = args.seed
        cfg["name"] = f"{cfg['name']}_s{args.seed}"
    if args.label_perm:
        cfg["label_perm"] = True
        cfg["name"] = args.name or cfg["name"] + "_labelperm"
    if args.no_weight_decay:
        cfg["weight_decay"] = 0.0
        cfg["name"] = args.name or cfg["name"] + "_nowd"
    if args.name:
        cfg["name"] = args.name

    from phlatent.train.grokking import train_grokking

    train_grokking(cfg)


if __name__ == "__main__":
    main()
