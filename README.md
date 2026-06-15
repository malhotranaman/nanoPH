# nanoPH

Persistent homology of foundation-model activations: research code for the M2R paper
*Persistent Homology for Characterizing Foundation Model Latent Spaces and Alignment Dynamics*.

We treat a layer's activations as a point cloud (one point per prompt, the last-token hidden state),
measure its shape with persistent homology (Vietoris-Rips H0/H1 barcodes), and summarise each barcode
with a 41-feature vector. We use this lens in four LLM settings:

- **Adversarial detection**: clean vs. adversarial prompts (BIPIA) on Mistral-7B.
- **Alignment training dynamics**: topology vs. behaviour during LoRA fine-tuning (HH-RLHF) across TinyLlama, Gemma, Phi-3, and Mistral.
- **Grokking**: topological change across a modular-arithmetic phase transition.
- **Chain-of-thought**: a probe-free topological signal for reasoning faithfulness (GSM8K).

> The paper's speech experiment (Whisper, ASVspoof / FLEURS) is maintained in a separate repository
> and is not included here.

## Install

Managed with [uv](https://github.com/astral-sh/uv), Python 3.11 (Apple-Silicon / MPS aware; bf16 +
sdpa, no CUDA required).

```bash
uv sync
uv run pytest -m "not slow"   # pure-topology core tests
```

## Pipeline

Each experiment is a thin CLI over the library in `src/phlatent/`. The shared three stages are:

```bash
# 1. extract activations (heavy, torch)
uv run python scripts/run_extract.py        --config configs/exp1_baseline.yaml
# 2. barcodes -> 41-feature summaries (light)
uv run python scripts/run_topology.py       --config configs/exp1_baseline.yaml
# 3. analyse
uv run python scripts/run_exp1_classify.py  --config configs/exp1_baseline.yaml
```

Other experiments: `run_exp2_*` (alignment dynamics), `run_grokking_*` (grokking), `run_exp3_*`
(chain-of-thought). Configs live in `configs/`.

## Layout

- `src/phlatent/`: `topology/` and `analysis/` are pure NumPy/SciPy (no torch); `extract/` and
  `train/` touch torch.
- `scripts/`: experiment CLIs. `configs/`: YAML. `tests/`: pure-core tests.
- `results/figures/`: the figures from the paper.

## Notes

- The 41-feature barcode summary is our own construction; the source paper describes the taxonomy but
  does not itemise it.
- Point cloud = one last-token hidden state per prompt; the seed and model revision are recorded in
  each activation's metadata sidecar.
- The distance metric is a config switch (default Euclidean; cosine also supported).

## License

MIT, see [LICENSE](LICENSE).
