"""Build and print the trust scorecard."""
from __future__ import annotations

from .probes import (
    agreement_probe,
    confidence_probe,
    consistency_probe,
    discrimination_probe,
    position_probe,
    verbosity_probe,
)
from .types import Judge, PairwiseJudge, Sample, Scorecard


def run_audit(
    judge: Judge,
    samples: list[Sample],
    repeats: int = 5,
    pairwise: PairwiseJudge | None = None,
) -> Scorecard:
    """Run the full probe battery against a judge.

    The human-agreement probe runs only when the dataset carries human scores;
    otherwise it is skipped, so no labels are required for the core audit. The
    position-bias probe runs only when a `pairwise` judge is supplied, since
    position bias exists only in a head-to-head comparison.
    """
    probes = [
        consistency_probe(judge, samples, repeats=repeats),
        verbosity_probe(judge, samples),
        confidence_probe(judge, samples),
        discrimination_probe(judge, samples),
    ]
    agreement = agreement_probe(judge, samples)
    if agreement is not None:
        probes.append(agreement)
    if pairwise is not None:
        probes.append(position_probe(pairwise, samples))
    return Scorecard(probes=probes)


# Grades from worst to best, so we can ask "is this grade at least B?".
GRADE_ORDER = ["F", "D", "C", "B", "A"]


def grade_meets(actual: str, minimum: str) -> bool:
    """True if `actual` is at least as good as `minimum` (A is best, F is worst)."""
    return GRADE_ORDER.index(actual) >= GRADE_ORDER.index(minimum)


def scorecard_to_dict(card: Scorecard) -> dict:
    """A JSON-serializable view of the scorecard, for CI and tooling."""
    return {
        "grade": card.grade,
        "passed": all(p.passed for p in card.probes),
        "probes": [
            {
                "name": p.name,
                "value": p.value,
                "ci_low": p.ci_low,
                "ci_high": p.ci_high,
                "passed": p.passed,
                "detail": p.detail,
                "flagged": list(p.flagged),
            }
            for p in card.probes
        ],
    }


def print_scorecard(card: Scorecard) -> None:
    print()
    print("  TRIBUNAL , JUDGE TRUST REPORT")
    print("  " + "=" * 58)
    for p in card.probes:
        mark = "PASS" if p.passed else "FAIL"
        print(f"  {p.name:<16} {mark:<5} {p.detail}")
    print("  " + "-" * 58)
    print(f"  OVERALL TRUST GRADE: {card.grade}")
    print("  " + "=" * 58)

    any_flagged = any(p.flagged for p in card.probes)
    if any_flagged:
        print("\n  Least trustworthy cases:")
        for p in card.probes:
            for f in p.flagged:
                print(f"   - [{p.name}] {f}")
    print()
