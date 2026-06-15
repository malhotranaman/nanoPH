"""Load a causal-LM + tokenizer for activation extraction. Imports torch/transformers (HEAVY).

Decoder-only models are LEFT-padded so the last sequence position (-1) is always the true final
token for every row. Our models (Mistral, Pythia, TinyLlama) use rotary position embeddings, which
are relative, so a constant left-pad offset does not change the real tokens' representations.
"""
from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..device import get_attn_implementation, get_device, resolve_dtype


def _from_pretrained(model_name, torch_dtype, attn, revision):
    kwargs = dict(revision=revision, attn_implementation=attn, output_hidden_states=True)
    try:  # transformers >=5 uses `dtype=`; older uses `torch_dtype=`
        return AutoModelForCausalLM.from_pretrained(model_name, dtype=torch_dtype, **kwargs)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch_dtype, **kwargs)


def load_model_and_tokenizer(
    model_name: str,
    *,
    device: torch.device | None = None,
    dtype: str | None = None,
    attn_implementation: str | None = None,
    revision: str | None = None,
):
    """Return ``(model, tokenizer)`` ready for last-token activation extraction."""
    device = device or get_device()
    torch_dtype = resolve_dtype(dtype, device)
    attn = attn_implementation or get_attn_implementation()

    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    tokenizer.padding_side = "left"      # last real token is at position -1
    tokenizer.truncation_side = "left"   # if truncating, keep the END (preserves the last token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = _from_pretrained(model_name, torch_dtype, attn, revision)
    model.to(device).eval()
    return model, tokenizer
