"""GSM8K loading + numeric answer grading for Exp 3 (CoT faithfulness). Uses `datasets` (no torch)."""
from __future__ import annotations

import re

COT_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."

_GOLD = re.compile(r"####\s*(-?[\d,]+(?:\.\d+)?)")
_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def extract_gold(answer_field: str) -> str | None:
    """GSM8K gold answers end with '#### <number>'."""
    m = _GOLD.search(answer_field)
    return m.group(1).replace(",", "") if m else None


def load_gsm8k(n: int | None = None, split: str = "test", seed: int = 0) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split=split).shuffle(seed=seed)
    if n:
        ds = ds.select(range(min(n, len(ds))))
    return [{"question": ex["question"], "gold": extract_gold(ex["answer"])} for ex in ds]


def extract_answer(text: str) -> str | None:
    """Final numeric answer: prefer the last \\boxed{...}, else the last number in the text."""
    boxed = re.findall(r"\\boxed\{([^}]*)\}", text)
    if boxed:
        nums = _NUM.findall(boxed[-1])
        if nums:
            return nums[-1].replace(",", "")
    nums = _NUM.findall(text)
    return nums[-1].replace(",", "") if nums else None


def grade(generated: str, gold: str | None) -> bool:
    a = extract_answer(generated)
    if a is None or gold is None:
        return False
    try:
        return abs(float(a) - float(gold)) < 1e-6
    except ValueError:
        return a == gold
