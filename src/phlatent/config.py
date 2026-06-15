"""Typed configuration loaded from ``configs/*.yaml``, plus environment bootstrap.

No torch import here, so scripts can ``bootstrap_env()`` (which sets PYTORCH_ENABLE_MPS_FALLBACK)
*before* any torch module is imported.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml


def bootstrap_env() -> None:
    """Load ``.env`` and ensure MPS fallback / tokenizer settings before torch loads."""
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except Exception:
        pass
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


@dataclass
class ModelConfig:
    name: str
    revision: str | None = None
    layers: list[int] | None = None        # explicit hidden_states indices; else evenly spaced
    n_probe_layers: int = 5
    include_embedding: bool = False
    dtype: str | None = None               # None -> auto (bf16 on accelerator, fp32 on cpu)
    attn_implementation: str | None = None
    batch_size: int = 16
    max_length: int = 128


@dataclass
class TopologyConfig:
    metric: str = "euclidean"              # or "cosine"
    maxdim: int = 1
    thresh: float = float("inf")
    n_subsamples: int = 64                 # B barcodes per (condition, layer)
    subsample_size: int | None = None      # m points/subsample; None -> fraction of N
    subsample_fraction: float = 0.8
    seed: int = 0
    point_cloud: str = "last_token"        # "last_token" (1 pt/prompt) | "token_level" (pooled tokens)
    tokens_per_prompt: int = 16            # K: last-K real tokens kept per prompt (token_level only)


@dataclass
class Exp1Config:
    name: str
    model: ModelConfig
    topology: TopologyConfig = field(default_factory=TopologyConfig)
    prompt_set: str = "smoke"
    n_per_condition: int | None = None
    results_dir: str = "results"
    activations_dir: str = "activations/exp1"
    seed: int = 0


def load_exp1(path) -> Exp1Config:
    raw = yaml.safe_load(Path(path).read_text())
    model = ModelConfig(**raw.pop("model"))
    topo = TopologyConfig(**(raw.pop("topology", None) or {}))
    return Exp1Config(model=model, topology=topo, **raw)


# --- Experiment 2: alignment training dynamics ---


@dataclass
class TrainConfig:
    n_train: int = 5000
    max_steps: int = 600
    save_steps: int = 50
    batch_size: int = 4
    grad_accum: int = 8
    learning_rate: float = 2e-4
    max_length: int = 512
    lora: dict = field(default_factory=lambda: {"r": 8, "alpha": 16, "dropout": 0.05})
    dtype: str | None = None               # None -> fp32 (small models); "bf16" for 7-8B on MPS
    stop_at: int | None = None             # halt after this global step (keeps max_steps for the LR
    #                                        schedule); used by the dense early-window re-run only


@dataclass
class Exp2Config:
    name: str
    base_model: str
    runs: dict                                  # run_label -> HH-RLHF subset (helpful|harmless|mixed)
    train: TrainConfig = field(default_factory=TrainConfig)
    topology: TopologyConfig = field(default_factory=TopologyConfig)
    eval_n_each: int = 250                       # benign/harmful/helpful prompts each (fixed eval set)
    n_probe_layers: int = 5
    behavior: dict = field(default_factory=lambda: {"max_new_tokens": 96, "batch_size": 8})
    extract_batch_size: int = 16                 # forward-pass batch for activation extraction (lower for 7-8B)
    source_name: str | None = None               # where checkpoints live (defaults to name); lets a
    #                                              token-level config reuse a last-token model's checkpoints
    checkpoints_dir: str = "checkpoints/exp2"
    activations_dir: str = "activations/exp2"
    results_dir: str = "results"
    seed: int = 0


def load_exp2(path) -> Exp2Config:
    raw = yaml.safe_load(Path(path).read_text())
    train = TrainConfig(**(raw.pop("train", None) or {}))
    topo = TopologyConfig(**(raw.pop("topology", None) or {}))
    return Exp2Config(train=train, topology=topo, **raw)
