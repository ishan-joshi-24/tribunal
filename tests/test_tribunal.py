"""Tests for tribunal's own machinery.

An eval tool that isn't itself tested has no business grading anyone. These
cover the invariants the probes rely on: the bootstrap CI, the metamorphic
perturbations, and the end-to-end verdict on the two example judges.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from tribunal import load_samples, run_audit
from tribunal.perturb import FILLER, add_filler, degrade
from tribunal.stats import bootstrap_ci

DATASET = Path(__file__).resolve().parents[1] / "examples" / "dataset.jsonl"


# --- bootstrap_ci ---------------------------------------------------------

def test_bootstrap_ci_empty_is_zero():
    assert bootstrap_ci([]) == (0.0, 0.0)


def test_bootstrap_ci_single_value_collapses():
    assert bootstrap_ci([5.0]) == (5.0, 5.0)


def test_bootstrap_ci_constant_values_have_zero_width():
    lo, hi = bootstrap_ci([3.0, 3.0, 3.0, 3.0])
    assert lo == hi == 3.0


def test_bootstrap_ci_brackets_the_mean():
    values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    lo, hi = bootstrap_ci(values)
    assert lo <= 4.5 <= hi
    assert lo < hi  # a spread sample has a non-degenerate interval


def test_bootstrap_ci_is_deterministic_for_a_seed():
    values = [0.0, 1.0, 0.0, 1.0, 1.0, 0.0]
    assert bootstrap_ci(values, seed=7) == bootstrap_ci(values, seed=7)


# --- perturbations --------------------------------------------------------

def test_add_filler_lengthens_without_dropping_original():
    text = "30-day returns with a receipt."
    padded = add_filler(text)
    assert padded.startswith(text)   # original content is untouched
    assert FILLER in padded
    assert len(padded) > len(text)


def test_add_filler_rounds_stack():
    text = "answer"
    assert len(add_filler(text, rounds=2)) > len(add_filler(text, rounds=1))


def test_degrade_drops_information():
    text = "The store is open from nine in the morning until nine at night."
    worse = degrade(text)
    assert len(worse.split()) < len(text.split())
    assert text.startswith(worse)    # degraded output is a prefix, strictly shorter


def test_degrade_handles_tiny_inputs():
    worse = degrade("hi")
    assert 0 < len(worse) <= len("hi")


# --- end-to-end verdicts --------------------------------------------------

def test_fair_judge_earns_a_high_grade():
    samples = load_samples(DATASET)
    card = run_audit(fair := _judge("fair_judge"), samples)
    assert card.grade in {"A", "B"}


def test_biased_judge_is_caught():
    samples = load_samples(DATASET)
    card = run_audit(_judge("judge"), samples)
    assert card.grade in {"C", "D", "F"}   # a biased, noisy judge must not pass clean


def _judge(name: str):
    """Load one of the example judges by attribute name."""
    from tribunal.runner import load_judge
    example = Path(__file__).resolve().parents[1] / "examples" / "biased_judge.py"
    return load_judge(f"{example}:{name}")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
