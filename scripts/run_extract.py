#!/usr/bin/env python
"""Stage 1 (HEAVY / GPU-MPS): prompts -> last-token activations saved to disk.

    uv run python scripts/run_extract.py --config configs/exp1_smoke.yaml

Run this once per model/prompt-set; everything downstream reads the saved .npz files.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from phlatent.config import bootstrap_env, load_exp1

bootstrap_env()  # MUST precede any torch import


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    cfg = load_exp1(ap.parse_args().config)

    import torch
    import transformers

    from phlatent.data.prompts import load_prompt_set
    from phlatent.device import describe, get_device
    from phlatent.extract.activations import extract_last_token_hidden_states
    from phlatent.extract.io import hash_prompts, save_activations
    from phlatent.extract.layers import evenly_spaced_layers
    from phlatent.extract.model_loader import load_model_and_tokenizer

    device = get_device()
    print(f"[extract] {describe(device)}")

    clean, adv = load_prompt_set(cfg.prompt_set, cfg.n_per_condition, seed=cfg.seed)
    print(f"[extract] prompts: {len(clean)} clean, {len(adv)} adversarial ({cfg.prompt_set})")

    model, tok = load_model_and_tokenizer(
        cfg.model.name, device=device, dtype=cfg.model.dtype,
        attn_implementation=cfg.model.attn_implementation, revision=cfg.model.revision,
    )
    n_layers = model.config.num_hidden_layers
    layers = cfg.model.layers or evenly_spaced_layers(
        n_layers, cfg.model.n_probe_layers, cfg.model.include_embedding
    )
    print(f"[extract] {cfg.model.name}: {n_layers} layers; probing hidden_states {layers}")

    outdir = Path(cfg.activations_dir) / cfg.name
    for cond, prompts in (("clean", clean), ("adversarial", adv)):
        arrays = extract_last_token_hidden_states(
            model, tok, prompts, layers,
            device=device, batch_size=cfg.model.batch_size, max_length=cfg.model.max_length,
        )
        meta = {
            "experiment": cfg.name, "condition": cond, "model": cfg.model.name,
            "revision": cfg.model.revision, "device": device.type,
            "dtype": str(next(model.parameters()).dtype), "n_prompts": len(prompts),
            "prompt_set": cfg.prompt_set, "prompt_hash": hash_prompts(prompts),
            "layer_indices": layers, "hidden_dim": int(arrays[layers[0]].shape[1]),
            "max_length": cfg.model.max_length, "seed": cfg.seed,
            "transformers": transformers.__version__, "torch": torch.__version__,
        }
        path = save_activations(outdir / cond, arrays, meta)
        print(f"[extract] saved {path}  shapes={ {l: arrays[l].shape for l in layers} }")


if __name__ == "__main__":
    main()
