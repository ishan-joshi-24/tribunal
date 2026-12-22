"""Build and print the trust scorecard."""
from __future__ import annotations

from .probes import (
    agreement_probe,
    confidence_probe,
    consistency_probe,
    discrimination_probe,
    verbosity_probe,
)
from .types import Judge, Sample, Scorecard


def run_audit(judge: Judge, samples: list[Sample], repeats: int = 5) -> Scorecard:
    """Run the full probe battery against a judge.

    The human-agreement probe runs only when the dataset carries human scores;
    otherwise it is skipped, so no labels are required for the core audit.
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
    return Scorecard(probes=probes)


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
