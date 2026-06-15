"""Dense early-window LoRA SFT for the Exp 2 "zoom" re-run (HEAVY: torch/transformers/peft).

Same recipe as ``train.lora_sft.train_run`` (reuses its ``TARGET_MODULES`` and ``_tokenize_dataset``),
but checkpoints every ``save_steps`` and **halts at ``stop_at``** via a TrainerCallback, while leaving
``max_steps`` at the original value so the linear-decay LR schedule is identical to the full run. The
early-window trajectory is therefore a faithful zoom of the original (modulo MPS bf16 nondeterminism),
not a separate short experiment. Last-token clouds only.
"""
from __future__ import annotations


def train_run_dense(
    base_model: str,
    subset: str,
    out_dir: str,
    *,
    n_train: int,
    max_steps: int,
    save_steps: int,
    stop_at: int,
    batch_size: int = 4,
    grad_accum: int = 8,
    lr: float = 2e-4,
    max_length: int = 256,
    lora: dict | None = None,
    seed: int = 0,
    dtype: str | None = None,
):
    """Fine-tune one run, saving a checkpoint every ``save_steps`` and stopping after ``stop_at``."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM, AutoTokenizer, DataCollatorForLanguageModeling,
        Trainer, TrainerCallback, TrainingArguments,
    )

    from ..data.hh_rlhf import load_chosen_texts
    from ..device import get_device, resolve_dtype
    from .lora_sft import TARGET_MODULES, _tokenize_dataset

    class _StopAt(TrainerCallback):
        """Halt (and force a checkpoint) once we pass ``stop_at`` -- the scheduler still spans max_steps."""
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step >= stop_at:  # control is mutated in place; HF reads it back
                control.should_training_stop = True
                control.should_save = True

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

    want_bf16 = (torch_dtype == torch.bfloat16)
    use_bf16 = (device.type == "cuda") or (device.type == "mps" and want_bf16)

    def _make_args(bf16_flag):
        return TrainingArguments(
            output_dir=out_dir, max_steps=max_steps,                  # full schedule; _StopAt halts early
            per_device_train_batch_size=batch_size, gradient_accumulation_steps=grad_accum,
            learning_rate=lr, save_strategy="steps", save_steps=save_steps, save_total_limit=None,
            logging_steps=5, seed=seed, report_to=[],
            bf16=bf16_flag, use_cpu=(device.type == "cpu"),
        )

    try:
        args = _make_args(use_bf16)
    except (ValueError, ImportError, RuntimeError) as e:
        print(f"[dense-finetune] bf16 TrainingArguments rejected ({e}); using bf16=False (native-bf16 weights)")
        args = _make_args(False)

    trainer = Trainer(
        model=model, args=args, train_dataset=train_ds,
        data_collator=DataCollatorForLanguageModeling(tok, mlm=False),
        callbacks=[_StopAt()],
    )
    print(f"[dense-finetune] {base_model} subset={subset}: dense to step {stop_at} "
          f"(checkpoint every {save_steps}; LR schedule spans max_steps={max_steps})")
    trainer.train()
    return out_dir
