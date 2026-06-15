"""Device / dtype / attention-implementation selection (Apple-Silicon aware).

This is the only place device choices are made. Never hard-code ``"cuda"`` or ``"mps"``
elsewhere. On Apple Silicon there is no CUDA, so bitsandbytes and flash-attention are
unavailable; we use bf16 (or fp16) + scaled-dot-product attention ("sdpa").
"""
from __future__ import annotations

import torch

_DTYPES = {
    "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
    "float16": torch.float16, "fp16": torch.float16, "half": torch.float16,
    "float32": torch.float32, "fp32": torch.float32, "float": torch.float32,
}


def get_device(prefer: str | None = None) -> torch.device:
    """Return the best available device, order mps > cuda > cpu (override with ``prefer``)."""
    if prefer:
        return torch.device(prefer)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def resolve_dtype(name: str | None, device: torch.device) -> torch.dtype:
    """Map a dtype name (or None=auto) to a torch dtype.

    Auto picks bf16 on accelerators (wider range than fp16 → fewer overflows on LLM
    activations) and fp32 on CPU.
    """
    if name:
        key = name.lower()
        if key not in _DTYPES:
            raise ValueError(f"Unknown dtype '{name}'. Choose from {sorted(set(_DTYPES))}.")
        return _DTYPES[key]
    return torch.bfloat16 if device.type in ("mps", "cuda") else torch.float32


def get_attn_implementation() -> str:
    """Attention backend that works everywhere we run (flash-attn is CUDA-only)."""
    return "sdpa"


def describe(device: torch.device | None = None) -> str:
    d = device or get_device()
    return f"device={d.type}, auto-dtype={resolve_dtype(None, d)}, attn={get_attn_implementation()}"
