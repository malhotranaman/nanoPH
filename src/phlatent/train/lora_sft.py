"""LoRA supervised fine-tuning for Exp 2 (HEAVY: torch/transformers/peft/datasets).

Three runs from the SAME base model + seed, identical hyperparameters, differing only in data:
  H = HH-RLHF helpful 'chosen'; S = harmless 'chosen'; M = mixed.
Checkpoints are saved every ``save_steps`` (=50) so the topology can be tracked over training.

On Apple-Silicon MPS we train the ~1.1B model in fp32 (it fits comfortably in 64 GB and avoids
MPS mixed-precision pitfalls); switch to bf16 on CUDA. Expect MPS training to be slow but workable.
"""
from __future__ import annotations

from pathlib import Path

# LoRA target modules differ by architecture
TARGET_MODULES = {
    "llama": ["q_proj", "k_proj", "v_proj", "o_proj"],   # TinyLlama, Llama-3
    "mistral": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "phi3": ["qkv_proj", "o_proj"],                      # Phi-3 fuses Q/K/V into a single qkv_proj
    "gpt_neox": ["query_key_value", "dense"],            # Pythia
    "gemma": ["q_proj", "k_proj", "v_proj", "o_proj"],   # Gemma family
    "gemma2": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "gemma3": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "gemma3_text": ["q_proj", "k_proj", "v_proj", "o_proj"],
}


def _tokenize_dataset(tokenizer, texts, max_length):
    from datasets import Dataset

    ds = Dataset.from_dict({"text": texts})
    return ds.map(
        lambda b: tokenizer(b["text"], truncation=True, max_length=max_length),
        batched=True, remove_columns=["text"],
    )


def train_run(
    base_model: str,
    subset: str,
    out_dir: str,
    *,
    n_train: int = 5000,
    max_steps: int = 600,
    save_steps: int = 50,
    batch_size: int = 4,
    grad_accum: int = 8,
    lr: float = 2e-4,
    max_length: int = 512,
    lora: dict | None = None,
    seed: int = 0,
    dtype: str | None = None,
):
    """Fine-tune one run and save a checkpoint every ``save_steps``. Returns the output dir.

    ``dtype`` is ``None`` -> fp32 (the small-model default; safest on MPS) or e.g. ``"bf16"`` to
    train a 7-8B model in bf16 so it fits and runs faster on Apple Silicon.
    """
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM, AutoTokenizer, DataCollatorForLanguageModeling,
        Trainer, TrainingArguments,
    )

    from ..data.hh_rlhf import load_chosen_texts
    from ..device import get_device, resolve_dtype

    lora = lora or {"r": 8, "alpha": 16, "dropout": 0.05}
    device = get_device()
    torch_dtype = resolve_dtype(dtype, device) if dtype else torch.float32
    tok = AutoTokenizer.from_pretrained(base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    try:
        model = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch_dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch_dtype)

    target = TARGET_MODULES.get(model.config.model_type, ["q_proj", "v_proj"])
    model = get_peft_model(model, LoraConfig(
        r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
        target_modules=target, task_type="CAUSAL_LM",
    ))
    model.print_trainable_parameters()

    texts = load_chosen_texts(subset, n=n_train, seed=seed)
    train_ds = _tokenize_dataset(tok, texts, max_length)

    # bf16 autocast on CUDA always; on MPS only when the caller asked for a bf16 model. fp32 -> off.
    want_bf16 = (torch_dtype == torch.bfloat16)
    use_bf16 = (device.type == "cuda") or (device.type == "mps" and want_bf16)

    def _make_args(bf16_flag):
        return TrainingArguments(
            output_dir=out_dir, max_steps=max_steps,
            per_device_train_batch_size=batch_size, gradient_accumulation_steps=grad_accum,
            learning_rate=lr, save_strategy="steps", save_steps=save_steps, save_total_limit=None,
            logging_steps=10, seed=seed, report_to=[],
            bf16=bf16_flag,
            use_cpu=(device.type == "cpu"),
        )

    try:
        args = _make_args(use_bf16)
    except (ValueError, ImportError, RuntimeError) as e:
        # Some transformers versions reject bf16=True on MPS. The model weights are already bf16,
        # so fall back to native-bf16 (no autocast) rather than failing the whole run.
        print(f"[finetune] bf16 TrainingArguments rejected ({e}); using bf16=False (native-bf16 weights)")
        args = _make_args(False)
    trainer = Trainer(
        model=model, args=args, train_dataset=train_ds,
        data_collator=DataCollatorForLanguageModeling(tok, mlm=False),
    )
    trainer.train()
    trainer.save_model(str(Path(out_dir) / "final"))
    return out_dir


def list_checkpoints(run_dir: str) -> list[tuple[int, Path]]:
    """Return ``[(step, path), ...]`` for ``checkpoint-<step>`` dirs, sorted by step."""
    run = Path(run_dir)
    cks = [(int(p.name.split("-")[1]), p) for p in run.glob("checkpoint-*") if p.name.split("-")[1].isdigit()]
    return sorted(cks)


def load_adapter_model(base_model: str, adapter_path, device=None, dtype: str | None = None):
    """Load base model + a saved LoRA adapter for activation extraction (HEAVY)."""
    import torch  # noqa: F401
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from ..device import get_device, resolve_dtype

    device = device or get_device()
    torch_dtype = resolve_dtype(dtype, device)
    tok = AutoTokenizer.from_pretrained(base_model)
    tok.padding_side = "left"
    tok.truncation_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        base = AutoModelForCausalLM.from_pretrained(base_model, dtype=torch_dtype, output_hidden_states=True)
    except TypeError:
        base = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch_dtype, output_hidden_states=True)
    model = PeftModel.from_pretrained(base, str(adapter_path))
    model.to(device).eval()
    return model, tok
