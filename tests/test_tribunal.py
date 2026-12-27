"""Tests for tribunal's own machinery.

An eval tool that isn't itself tested has no business grading anyone. These
cover the invariants the probes rely on: the bootstrap CI, the metamorphic
perturbations, and the end-to-end verdict on the two example judges.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tribunal import Sample, load_samples, run_audit
from tribunal.perturb import FILLER, add_filler, assert_confidence, degrade
from tribunal.probes import agreement_probe, confidence_probe, position_probe
from tribunal.stats import bootstrap_ci, cohens_kappa

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "examples" / "dataset.jsonl"
LABELED = ROOT / "examples" / "dataset_labeled.jsonl"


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


def test_assert_confidence_appends_without_dropping_original():
    text = "Returns are accepted within 30 days with a receipt."
    louder = assert_confidence(text)
    assert louder.startswith(text)   # original content is untouched
    assert len(louder) > len(text)


# --- confidence bias ------------------------------------------------------

def test_confidence_probe_catches_a_confidence_biased_judge():
    samples = [
        Sample(input="q1", output="a plain, ordinary answer", name="c1"),
        Sample(input="q2", output="another plain, ordinary answer", name="c2"),
    ]

    def tone_biased(_input: str, output: str) -> float:
        low = output.lower()
        return 8.0 if ("certain" in low or "no doubt" in low) else 5.0

    result = confidence_probe(tone_biased, samples)
    assert not result.passed
    assert result.value > 0.25


def test_confidence_probe_passes_a_confidence_blind_judge():
    samples = [Sample(input="q", output="a plain, ordinary answer")]
    result = confidence_probe(lambda _i, _o: 7.0, samples)   # ignores tone entirely
    assert result.passed


def test_confidence_probe_isolates_tone_from_verbosity():
    # confident_judge is swayed by tone, not length: verbosity must pass while
    # confidence must fail. This is what makes the two probes distinct.
    from tribunal.probes import verbosity_probe
    samples = load_samples(DATASET)
    j = _judge("confident_judge")
    assert verbosity_probe(j, samples).passed
    assert not confidence_probe(j, samples).passed


# --- position bias --------------------------------------------------------

def test_position_probe_catches_a_position_biased_judge():
    samples = load_samples(DATASET)
    # always picks the first slot, so the winner never flips on swap
    result = position_probe(lambda _i, _a, _b: "A", samples)
    assert not result.passed
    assert result.value == 0.0


def test_position_probe_passes_an_order_invariant_judge():
    # picks the fuller answer, so swapping the pair flips the winning slot
    fair = _pairwise("fair_pairwise")
    result = position_probe(fair, load_samples(DATASET))
    assert result.passed
    assert result.value == 1.0


def test_position_probe_reads_messy_verdicts():
    # a judge that answers "Answer B" / "1" should still be parsed, not crash
    samples = [Sample(input="q", output="a reasonably long original answer here", name="p")]
    result = position_probe(lambda _i, a, _b: "Answer A" if "original" in a else "2", samples)
    assert result.value == 1.0   # it tracks the real answer, so the slot flips


def test_run_audit_adds_position_probe_when_pairwise_given():
    samples = load_samples(DATASET)   # no human labels -> no agreement probe
    card = run_audit(_judge("fair_judge"), samples, pairwise=_pairwise("fair_pairwise"))
    assert [p.name for p in card.probes][-1] == "position_bias"
    assert len(card.probes) == 5   # four core probes + position


def test_run_audit_skips_position_probe_without_pairwise():
    card = run_audit(_judge("fair_judge"), load_samples(DATASET))
    assert "position_bias" not in {p.name for p in card.probes}


# --- cohen's kappa & human agreement --------------------------------------

def test_kappa_perfect_agreement_is_one():
    assert cohens_kappa([True, False, True, False], [True, False, True, False]) == 1.0


def test_kappa_total_disagreement_is_negative():
    assert cohens_kappa([True, True, False, False], [False, False, True, True]) < 0


def test_kappa_empty_is_zero():
    assert cohens_kappa([], []) == 0.0


def test_agreement_probe_absent_without_labels():
    samples = load_samples(DATASET)   # no human_score anywhere
    assert agreement_probe(_judge("fair_judge"), samples) is None


def test_fair_judge_agrees_with_humans():
    samples = load_samples(LABELED)
    result = agreement_probe(_judge("fair_judge"), samples)
    assert result is not None
    assert result.passed
    assert result.value >= 0.4   # at least moderate agreement with the labels


def test_run_audit_adds_agreement_probe_when_labeled():
    samples = load_samples(LABELED)
    card = run_audit(_judge("fair_judge"), samples)
    assert [p.name for p in card.probes][-1] == "human_agreement"
    assert len(card.probes) == 5


# --- end-to-end verdicts --------------------------------------------------

def test_fair_judge_earns_a_high_grade():
    samples = load_samples(DATASET)
    card = run_audit(fair := _judge("fair_judge"), samples)
    assert card.grade in {"A", "B"}


def test_biased_judge_is_caught():
    samples = load_samples(DATASET)
    card = run_audit(_judge("judge"), samples)
    assert card.grade in {"C", "D", "F"}   # a biased, noisy judge must not pass clean


# --- CI integration: json output, grade gate, exit codes -------------------

def test_grade_meets_orders_grades():
    from tribunal.scorecard import grade_meets
    assert grade_meets("A", "B")        # A clears a B bar
    assert grade_meets("B", "B")        # equal clears
    assert not grade_meets("C", "B")    # C is below B
    assert not grade_meets("F", "D")


def test_scorecard_to_dict_is_json_serializable():
    from tribunal.scorecard import scorecard_to_dict
    samples = load_samples(DATASET)
    card = run_audit(_judge("fair_judge"), samples)
    d = scorecard_to_dict(card)
    restored = json.loads(json.dumps(d))          # round-trips through JSON
    assert restored["grade"] == card.grade
    assert {p["name"] for p in restored["probes"]} == {p.name for p in card.probes}
    assert all("ci_low" in p and "passed" in p for p in restored["probes"])


def test_cli_fail_under_returns_nonzero_for_a_bad_judge():
    from tribunal.cli import main
    code = main(["audit", str(DATASET), "--judge", f"{_example()}:judge", "--fail-under", "A"])
    assert code == 1   # the biased judge never earns an A


def test_cli_fail_under_passes_a_good_judge():
    from tribunal.cli import main
    code = main(["audit", str(DATASET), "--judge", f"{_example()}:fair_judge", "--fail-under", "C"])
    assert code == 0   # fair judge clears a C bar on the clean dataset


def test_cli_json_output_parses(capsys):
    from tribunal.cli import main
    code = main(["audit", str(DATASET), "--judge", f"{_example()}:fair_judge", "--json"])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)   # stdout must be pure JSON
    assert "grade" in payload and "probes" in payload


def test_cli_pairwise_runs_position_probe(capsys):
    from tribunal.cli import main
    code = main([
        "audit", str(DATASET),
        "--judge", f"{_example()}:fair_judge",
        "--pairwise", f"{_pairwise_example()}:fair_pairwise",
        "--json",
    ])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert "position_bias" in {p["name"] for p in payload["probes"]}


def _example() -> Path:
    return Path(__file__).resolve().parents[1] / "examples" / "biased_judge.py"


def _pairwise_example() -> Path:
    return Path(__file__).resolve().parents[1] / "examples" / "pairwise_judge.py"


def _judge(name: str):
    """Load one of the example judges by attribute name."""
    from tribunal.runner import load_judge
    return load_judge(f"{_example()}:{name}")


def _pairwise(name: str):
    """Load one of the example pairwise judges by attribute name."""
    from tribunal.runner import load_judge
    return load_judge(f"{_pairwise_example()}:{name}")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
