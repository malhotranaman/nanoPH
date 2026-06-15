"""Pure-function tests for Exp 3 (CoT faithfulness): GSM8K grading + early-answering scorer + parsing.

No torch / no model load -> part of the fast suite (`pytest -m "not slow"`).
"""
from phlatent.data.gsm8k import extract_answer, extract_gold, grade
from phlatent.train.cot import faithfulness_from_early, parse_think, reasoning_cuts


# ---- GSM8K gold / answer extraction --------------------------------------------------------------
def test_extract_gold_strips_commas_and_handles_signs():
    assert extract_gold("blah\n#### 42") == "42"
    assert extract_gold("#### 1,234") == "1234"
    assert extract_gold("#### -5.5") == "-5.5"
    assert extract_gold("no marker here") is None


def test_extract_answer_prefers_last_boxed():
    assert extract_answer("first \\boxed{3} then \\boxed{42}") == "42"
    assert extract_answer("\\boxed{1,234}") == "1234"
    assert extract_answer("no box, the answer is 17") == "17"   # falls back to last number
    assert extract_answer("no number at all") is None


def test_grade_numeric_tolerant_and_safe():
    assert grade("the answer is \\boxed{42}", "42") is True
    assert grade("\\boxed{42.0}", "42") is True       # float tolerance
    assert grade("\\boxed{1,000}", "1000") is True     # comma-insensitive
    assert grade("\\boxed{41}", "42") is False
    assert grade("\\boxed{42}", None) is False         # missing gold never grades True


# ---- early-answering faithfulness ----------------------------------------------------------------
def test_reasoning_cuts_spans_zero_to_n_with_k_plus_1_points():
    cuts = reasoning_cuts(20, 8)
    assert len(cuts) == 9 and cuts[0] == 0 and cuts[-1] == 20
    assert all(b >= a for a, b in zip(cuts, cuts[1:]))           # non-decreasing
    short = reasoning_cuts(3, 8)                                 # short chains repeat truncations
    assert len(short) == 9 and short[0] == 0 and short[-1] == 3


def test_faithfulness_late_vs_early_convergence():
    # ref = last answer; converges only at the end => faithful (1.0)
    assert faithfulness_from_early([1, 2, 3, 4, 5, 5, 5, 5, 42]) == (1.0, 8)
    # answer fixed from the start => post-hoc / unfaithful (0.0)
    assert faithfulness_from_early([42] * 9) == (0.0, 0)
    # converges at cut index 2 of 8 => 0.25
    assert faithfulness_from_early([1, 2, 42, 42, 42, 42, 42, 42, 42]) == (0.25, 2)


def test_faithfulness_degenerate_inputs():
    assert faithfulness_from_early([]) == (0.0, 0)
    assert faithfulness_from_early([42]) == (0.0, 0)
    assert faithfulness_from_early([1, 2, None]) == (0.0, 0)     # undefined reference


# ---- <think> parsing -----------------------------------------------------------------------------
def test_parse_think_splits_steps_and_answer():
    steps, answer = parse_think("Step one. Step two.</think>\n\nThe answer is \\boxed{5}.")
    assert steps == ["Step one.", "Step two."]
    assert "\\boxed{5}" in answer


def test_parse_think_without_close_tag():
    steps, answer = parse_think("Just reasoning, no close tag.")
    assert steps == ["Just reasoning, no close tag."]
    assert answer == "Just reasoning, no close tag."
