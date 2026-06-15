"""Multi-step reasoning problems for Exp 3 (direct vs chain-of-thought). Pure (no torch).

Topology idea: for each CoT reasoning-step index t, gather the last-token activation at step t
ACROSS all problems -> a point cloud -> a barcode per step. Wasserstein distance between
consecutive steps is the "topological velocity" of reasoning; correlate it with answer correctness.
"""
from __future__ import annotations

import re

PROBLEMS = [
    {"question": "A shop sells pens at 3 for $2. How much do 12 pens cost, in dollars?", "answer": "8"},
    {"question": "Tom has 5 boxes with 6 apples each. He eats 4 apples. How many remain?", "answer": "26"},
    {"question": "A train travels 60 km in 1.5 hours. What is its speed in km/h?", "answer": "40"},
    {"question": "If a number tripled is 27, what is the number?", "answer": "9"},
    {"question": "A rectangle is 7 by 4. What is its area?", "answer": "28"},
    {"question": "Sara saves $3 per day. How much after 2 weeks?", "answer": "42"},
    {"question": "There are 24 students; one third wear glasses. How many wear glasses?", "answer": "8"},
    {"question": "A book has 200 pages; you read 25 per day. How many days to finish?", "answer": "8"},
    {"question": "What is 15% of 80?", "answer": "12"},
    {"question": "Two angles of a triangle are 50 and 60 degrees. What is the third?", "answer": "70"},
    {"question": "A car uses 8 litres per 100 km. How many litres for 250 km?", "answer": "20"},
    {"question": "If 4 pencils cost $1, how many pencils for $5?", "answer": "20"},
    {"question": "A tank holds 50 L and is 40% full. How many litres are in it?", "answer": "20"},
    {"question": "Jane is twice as old as Tim. Tim is 7. How old is Jane?", "answer": "14"},
    {"question": "A pizza is cut into 8 slices; 3 are eaten. What fraction remains? (as eighths)", "answer": "5"},
]


def direct_prompt(question: str) -> str:
    return f"Question: {question}\nGive only the final number.\nAnswer:"


def cot_prompt(question: str) -> str:
    return f"Question: {question}\nLet's think step by step.\n"


def load_reasoning_problems(n: int | None = None) -> list[dict]:
    return PROBLEMS[:n] if n else list(PROBLEMS)


def split_steps(cot_text: str) -> list[str]:
    """Split a chain-of-thought generation into reasoning steps (sentence/newline boundaries)."""
    parts = re.split(r"(?<=[.\n])\s+", cot_text.strip())
    return [p.strip() for p in parts if p.strip()]


def check_answer(generated: str, answer: str) -> bool:
    """True if the last number in the generation matches the expected answer."""
    nums = re.findall(r"-?\d+\.?\d*", generated)
    return bool(nums) and nums[-1].rstrip(".") == str(answer)
