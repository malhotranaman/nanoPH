"""Heavy half: LoRA fine-tuning + behavioural evaluation for Exp 2 (imports torch/transformers/peft).

``behavior.is_refusal`` / ``behavior.refusal_rate`` are pure (string heuristics) and torch-free;
everything else here loads models.
"""
