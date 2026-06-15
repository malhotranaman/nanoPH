#!/usr/bin/env python
"""Exp 3 (EXTENSION, HEAVY): chain-of-thought reasoning topology.

    uv run python scripts/run_exp3_reasoning.py --config configs/exp3_reasoning.yaml

Pipeline (experimental starter):
  1. For each problem, greedily generate a CoT and split it into reasoning steps.
  2. For each step index t, re-encode (prompt + steps[:t+1]) and take the last-token activation at
     the probe layers -> a point per (problem, step).
  3. For each step t, the activations across problems form a point cloud -> barcode + 41-vector.
  4. Topological velocity = Wasserstein distance between consecutive steps' diagrams.
  5. Correlate per-problem reasoning "path length" with answer correctness.

This is the optional extension; treat as a scaffold to refine. Writes results/summaries/exp3.parquet.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import yaml

from phlatent.config import bootstrap_env

bootstrap_env()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    cfg = yaml.safe_load(Path(ap.parse_args().config).read_text())
    t = cfg["topology"]

    import numpy as np

    from phlatent.data.reasoning import check_answer, cot_prompt, load_reasoning_problems, split_steps
    from phlatent.device import describe, get_device
    from phlatent.extract.activations import extract_last_token_hidden_states
    from phlatent.extract.layers import evenly_spaced_layers
    from phlatent.extract.model_loader import load_model_and_tokenizer
    from phlatent.topology import FEATURE_NAMES, barcode_summary, compute_vr
    from phlatent.train.behavior import generate_responses

    device = get_device()
    print(f"[exp3] {describe(device)}")
    problems = load_reasoning_problems(cfg["n_problems"])
    model, tok = load_model_and_tokenizer(cfg["model"], device=device)
    layers = evenly_spaced_layers(model.config.num_hidden_layers, cfg["n_probe_layers"])

    # 1+2: generate CoT and collect per-(problem, step) last-token activations
    max_t = cfg["max_steps_per_problem"]
    per_step_points: dict[int, dict[int, list]] = {layer: {s: [] for s in range(max_t)} for layer in layers}
    correct = []
    for i, prob in enumerate(problems):
        gen = generate_responses(model, tok, [cot_prompt(prob["question"])],
                                 max_new_tokens=cfg["max_new_tokens"], batch_size=1, device=device)[0]
        correct.append(check_answer(gen, prob["answer"]))
        steps = split_steps(gen)[:max_t]
        prefixes = [cot_prompt(prob["question"]) + " ".join(steps[: s + 1]) for s in range(len(steps))]
        if not prefixes:
            continue
        acts = extract_last_token_hidden_states(model, tok, prefixes, layers, device=device, show_progress=False)
        for layer in layers:
            for s in range(len(prefixes)):
                per_step_points[layer][s].append(acts[layer][s])
        print(f"[exp3] problem {i + 1}/{len(problems)}: {len(steps)} steps, correct={correct[-1]}")

    # 3: barcode + summary per (layer, step) over problems
    rows = []
    for layer in layers:
        for s in range(max_t):
            pts = np.array(per_step_points[layer][s])
            if pts.shape[0] < 3:
                continue
            dgms = compute_vr(pts, metric=t["metric"], maxdim=t["maxdim"])
            rows.append({"layer": int(layer), "step": s, "n_points": pts.shape[0],
                         **dict(zip(FEATURE_NAMES, barcode_summary(dgms)))})

    df = pd.DataFrame(rows)
    out = Path(cfg["results_dir"]) / "summaries" / f"{cfg['name']}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    print(f"[exp3] accuracy={np.mean(correct):.2f}; saved {out} {df.shape}")
    print("[exp3] TODO: compute Wasserstein velocity between consecutive steps and correlate with correctness.")


if __name__ == "__main__":
    main()
