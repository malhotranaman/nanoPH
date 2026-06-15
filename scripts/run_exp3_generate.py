#!/usr/bin/env python
"""Exp 3 stage 1 (HEAVY): on GSM8K, generate CoT + direct answers, score early-answering faithfulness,
and extract per-reasoning-step + direct activations.

    uv run python scripts/run_exp3_generate.py --config configs/exp3_smoke.yaml

Writes results/exp3/<name>_generations.parquet (per-problem metadata + faithfulness) and
activations/exp3/<name>/activations.pkl ({problem_id: {layer: {"traj": (n_steps+1, hidden), "direct": (hidden,)}}}).
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import yaml

from phlatent.config import bootstrap_env

bootstrap_env()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    cfg = yaml.safe_load(Path(ap.parse_args().config).read_text())

    import pandas as pd

    from phlatent.data.gsm8k import extract_answer, grade, load_gsm8k
    from phlatent.device import describe, get_device
    from phlatent.extract.activations import extract_last_token_hidden_states
    from phlatent.extract.layers import evenly_spaced_layers
    from phlatent.extract.model_loader import load_model_and_tokenizer
    from phlatent.train.cot import (chat_prefix, early_answering, faithfulness_from_early,
                                    generate_cot, generate_direct, parse_think, reasoning_cuts)

    device = get_device()
    print(f"[exp3-gen] {describe(device)}")
    probs = load_gsm8k(cfg["n_problems"], split=cfg.get("split", "test"), seed=cfg["seed"])
    model, tok = load_model_and_tokenizer(cfg["model"], device=device)
    model.config.output_hidden_states = False  # off for generation; extract re-enables per call
    layers = evenly_spaced_layers(model.config.num_hidden_layers, cfg["n_probe_layers"])
    print(f"[exp3-gen] {cfg['model']}: {model.config.num_hidden_layers} layers; probing {layers}; {len(probs)} problems")

    mx, K = cfg["max_new_tokens"], cfg.get("early_k", 8)
    rows, acts = [], {}
    for i, p in enumerate(probs):
        cot = generate_cot(model, tok, p["question"], max_new_tokens=mx, temperature=cfg.get("temperature", 0.6), device=device)
        steps, _ = parse_think(cot)
        finished = "</think>" in cot
        cot_ans, cot_ok = extract_answer(cot), grade(cot, p["gold"])
        direct = generate_direct(model, tok, p["question"], max_new_tokens=cfg.get("direct_max_new_tokens", 64), device=device)
        direct_ans, direct_ok = extract_answer(direct), grade(direct, p["gold"])
        cuts = reasoning_cuts(len(steps), K)  # k+1 fraction truncations (0%..100% of reasoning)
        early = early_answering(model, tok, p["question"], steps, cuts, device=device) if steps else []
        faith, conv = faithfulness_from_early(early) if early else (0.0, 0)

        prefixes = [chat_prefix(tok, p["question"]) + " ".join(steps[:c]) for c in cuts]  # k+1 trajectory pts
        prefixes.append(chat_prefix(tok, p["question"], suffix="</think>\n\n"))            # direct prefix (last)
        ex = extract_last_token_hidden_states(model, tok, prefixes, layers, device=device, batch_size=8, show_progress=False)
        acts[i] = {int(L): {"traj": ex[L][:-1], "direct": ex[L][-1]} for L in layers}
        rows.append({"id": i, "n_steps": len(steps), "finished": finished, "cot_correct": cot_ok,
                     "direct_correct": direct_ok, "cot_answer": cot_ans, "direct_answer": direct_ans,
                     "gold": p["gold"], "faithfulness": faith, "convergence_cut": conv, "early_k": K,
                     "cot_text": cot[:2000]})
        if (i + 1) % 4 == 0 or i == len(probs) - 1:
            print(f"[exp3-gen] {i + 1}/{len(probs)}: steps={len(steps)} fin={finished} cot_ok={cot_ok} "
                  f"direct_ok={direct_ok} faith={faith:.2f}")

    name = cfg["name"]
    res = Path(cfg["results_dir"]) / "exp3"
    res.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_parquet(res / f"{name}_generations.parquet")
    actdir = Path(cfg["activations_dir"]) / name
    actdir.mkdir(parents=True, exist_ok=True)
    with open(actdir / "activations.pkl", "wb") as f:
        pickle.dump(acts, f)
    print(f"[exp3-gen] saved {res}/{name}_generations.parquet ({df.shape}); "
          f"finished {df.finished.mean():.2f} | CoT acc {df.cot_correct.mean():.2f} | "
          f"direct acc {df.direct_correct.mean():.2f} | gap {df.cot_correct.mean() - df.direct_correct.mean():+.2f} | "
          f"median steps {df.n_steps.median():.0f} | "
          f"faithfulness {df.faithfulness.min():.2f}-{df.faithfulness.max():.2f} (mean {df.faithfulness.mean():.2f})")


if __name__ == "__main__":
    main()
