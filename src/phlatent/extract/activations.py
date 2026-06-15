"""Extract hidden states at chosen layers as point clouds. Imports torch (HEAVY).

Two cloud constructions, both returning ``{layer_index: (n_points, hidden_dim) float32 ndarray}``:

- ``extract_last_token_hidden_states`` — one point per prompt (the last real token). ``n_points``
  equals ``n_prompts``. This is Exp 2's established last-token cloud.
- ``extract_token_level_hidden_states`` — the last K real tokens of every prompt, *pooled* across
  all prompts into one big cloud per layer. ``n_points`` ≈ ``sum_p min(K, len_p)``. This is the
  richer, paper-faithful construction; the track stage subsamples small clouds from this pool.

Both are left-padding aware (the loaders left-pad, so real tokens are the rightmost positions).
"""
from __future__ import annotations

import numpy as np
import torch
from tqdm.auto import tqdm


@torch.inference_mode()
def extract_last_token_hidden_states(
    model,
    tokenizer,
    prompts: list[str],
    layers,
    *,
    device: torch.device | None = None,
    batch_size: int = 16,
    max_length: int = 128,
    show_progress: bool = True,
) -> dict[int, np.ndarray]:
    device = device or next(model.parameters()).device
    layers = [int(l) for l in layers]
    buffers: dict[int, list[np.ndarray]] = {l: [] for l in layers}

    for start in tqdm(range(0, len(prompts), batch_size), desc="extract", disable=not show_progress):
        batch = prompts[start : start + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
        enc = {k: v.to(device) for k, v in enc.items()}
        hidden_states = model(**enc, output_hidden_states=True).hidden_states  # tuple len n_layers+1
        for l in layers:
            # left padding => the true final token is the last position for every row
            vec = hidden_states[l][:, -1, :].float().cpu().numpy()
            buffers[l].append(vec)
        if device.type == "mps":
            torch.mps.empty_cache()

    return {l: np.concatenate(v, axis=0) for l, v in buffers.items()}


@torch.inference_mode()
def extract_token_level_hidden_states(
    model,
    tokenizer,
    prompts: list[str],
    layers,
    *,
    device: torch.device | None = None,
    batch_size: int = 16,
    max_length: int = 128,
    tokens_per_prompt: int = 16,
    show_progress: bool = True,
) -> dict[int, np.ndarray]:
    """Pool the last ``tokens_per_prompt`` real tokens of every prompt into one cloud per layer.

    Returns ``{layer_index: (total_tokens, hidden_dim) float32 ndarray}`` where ``total_tokens`` is
    the count of real (non-padding) tokens kept across all prompts. Padding is excluded via the
    attention mask, so short prompts simply contribute fewer than ``K`` points.
    """
    device = device or next(model.parameters()).device
    layers = [int(l) for l in layers]
    k = int(tokens_per_prompt)
    buffers: dict[int, list[np.ndarray]] = {l: [] for l in layers}

    for start in tqdm(range(0, len(prompts), batch_size), desc="extract-tok", disable=not show_progress):
        batch = prompts[start : start + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
        enc = {k_: v.to(device) for k_, v in enc.items()}
        hidden_states = model(**enc, output_hidden_states=True).hidden_states  # tuple len n_layers+1
        # left padding => real tokens are the rightmost positions; keep the last K of them
        mask_k = enc["attention_mask"][:, -k:].bool()                          # (B, min(K,T))
        for l in layers:
            hs_k = hidden_states[l][:, -k:, :]                                 # (B, min(K,T), dim)
            vec = hs_k[mask_k].float().cpu().numpy()                           # (n_real_in_batch, dim)
            buffers[l].append(vec)
        if device.type == "mps":
            torch.mps.empty_cache()

    return {l: np.concatenate(v, axis=0) for l, v in buffers.items()}
