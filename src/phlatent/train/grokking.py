"""Grokking on modular addition (and a 2-cyclic "torus" variant): 1-layer transformer + dense ckpt.

HEAVY (torch). Saves the token-embedding matrix (the point cloud for PH) + train/test accuracy at
each checkpoint. ``task: torus`` learns componentwise addition on Z_p x Z_q, whose grokked embedding
should lie on a TORUS (two independent angles) -> PH (maxdim=2) can test for H1 rank 2 + an H2 void.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


def make_data(p: int, train_frac: float, seed: int = 0, label_perm: bool = False):
    """(a+b) mod p over all p^2 pairs; sequences [a, b, '='] ('=' id = p)."""
    a = torch.arange(p).repeat_interleave(p)
    b = torch.arange(p).repeat(p)
    eq = torch.full_like(a, p)
    x = torch.stack([a, b, eq], dim=1)
    y = (a + b) % p
    if label_perm:
        g = torch.Generator().manual_seed(seed + 1)
        y = y[torch.randperm(p * p, generator=g)]
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(p * p, generator=g)
    n_train = int(train_frac * p * p)
    return x, y, perm[:n_train], perm[n_train:]


def make_data_torus(p: int, q: int, train_frac: float, seed: int = 0, label_perm: bool = False):
    """Tokens 0..p*q-1 encode pairs (i,j)=(t//q, t%q) in Z_p x Z_q; target is the componentwise sum.

    A grokked model places token (i,j) on a TORUS (an angle in Z_p x an angle in Z_q).
    """
    N = p * q
    ta = torch.arange(N).repeat_interleave(N)
    tb = torch.arange(N).repeat(N)
    eq = torch.full_like(ta, N)
    x = torch.stack([ta, tb, eq], dim=1)
    ci = (ta // q + tb // q) % p
    cj = (ta % q + tb % q) % q
    y = ci * q + cj
    if label_perm:
        g = torch.Generator().manual_seed(seed + 1)
        y = y[torch.randperm(N * N, generator=g)]
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(N * N, generator=g)
    n_train = int(train_frac * N * N)
    return x, y, perm[:n_train], perm[n_train:]


class GrokkTransformer(nn.Module):
    """Minimal 1-layer transformer (no LayerNorm, full attention) à la Nanda."""

    def __init__(self, vocab_size: int, n_classes: int, d_model: int = 128, n_heads: int = 4, d_mlp: int = 512):
        super().__init__()
        self.n_tokens = n_classes  # value tokens (excludes the '=' token); the PH point cloud
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Parameter(torch.randn(3, d_model) * 0.02)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d_model, d_mlp), nn.ReLU(), nn.Linear(d_mlp, d_model))
        self.unembed = nn.Linear(d_model, n_classes)

    def forward(self, x):
        h = self.embed(x) + self.pos
        att, _ = self.attn(h, h, h, need_weights=False)
        h = h + att
        h = h + self.mlp(h)
        return self.unembed(h[:, -1, :])

    def embedding_matrix(self) -> np.ndarray:
        return self.embed.weight.detach()[: self.n_tokens].float().cpu().numpy()


def _checkpoint_steps(max_steps: int, log_every: int) -> set[int]:
    return set(range(0, max_steps + 1, log_every)) | {max_steps}


def train_grokking(cfg: dict) -> list[dict]:
    """Train and densely checkpoint embedding matrices + accuracy. ``cfg`` is the loaded YAML dict."""
    import pandas as pd

    from ..device import get_device

    device = get_device()
    torch.manual_seed(cfg["seed"])
    task = cfg.get("task", "modular_add")
    p = cfg["p"]
    if task == "torus":
        q = cfg["q"]
        x, y, tr, te = make_data_torus(p, q, cfg["train_frac"], cfg["seed"], cfg.get("label_perm", False))
        vocab_size, n_classes = p * q + 1, p * q
    else:
        x, y, tr, te = make_data(p, cfg["train_frac"], cfg["seed"], cfg.get("label_perm", False))
        vocab_size, n_classes = p + 1, p
    x, y, tr, te = x.to(device), y.to(device), tr.to(device), te.to(device)
    model = GrokkTransformer(vocab_size, n_classes, cfg["d_model"], cfg["n_heads"], cfg["d_mlp"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"], betas=(0.9, 0.98))
    loss_fn = nn.CrossEntropyLoss()

    embdir = Path(cfg["checkpoints_dir"]) / cfg["name"] / "embeddings"
    embdir.mkdir(parents=True, exist_ok=True)
    save_steps = _checkpoint_steps(cfg["max_steps"], cfg["log_every"])
    log = []
    print(f"[grok] device={device.type} task={task} p={p} classes={n_classes} "
          f"train={len(tr)} test={len(te)} steps={cfg['max_steps']}")
    for step in range(cfg["max_steps"] + 1):
        model.train()
        loss = loss_fn(model(x[tr]), y[tr])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in save_steps:
            model.eval()
            with torch.inference_mode():
                tr_acc = (model(x[tr]).argmax(-1) == y[tr]).float().mean().item()
                te_acc = (model(x[te]).argmax(-1) == y[te]).float().mean().item()
            np.save(embdir / f"step_{step}.npy", model.embedding_matrix())
            log.append({"step": step, "train_acc": tr_acc, "test_acc": te_acc, "loss": float(loss.item())})
            if step % (cfg["log_every"] * 10) == 0 or step == cfg["max_steps"]:
                print(f"[grok] step {step:>6}: train {tr_acc:.3f}  test {te_acc:.3f}  loss {loss.item():.4f}")

    resdir = Path(cfg["results_dir"]) / "grokking"
    resdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(log).to_parquet(resdir / f"{cfg['name']}_acc.parquet")
    print(f"[grok] {cfg['name']}: {len(log)} checkpoints; final test acc {log[-1]['test_acc']:.3f}")
    return log
