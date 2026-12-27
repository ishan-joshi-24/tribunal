"""Core data types for tribunal."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

# A judge takes (input, output) and returns a numeric score (higher = better).
# This wraps whatever prompt + model you actually use.
Judge = Callable[[str, str], float]

# A pairwise judge takes (input, answer_a, answer_b) and returns the winner,
# "A" or "B". This is the natural interface for a comparison judge, and it is
# where position bias lives: a leaning toward whichever answer is shown first.
PairwiseJudge = Callable[[str, str, str], str]

# Scores at or above this count as a "pass" verdict (used by the consistency probe).
PASS_THRESHOLD = 6.0


@dataclass
class Sample:
    """One thing the judge grades: an input and the output under evaluation.

    `human_score` is optional. When present (a human's 0-10 rating), the
    agreement probe can measure how well the judge tracks human judgement. It is
    the only place ground truth enters, and it grounds out in a person, not
    another model, so the no-regress guarantee holds.
    """
    input: str
    output: str
    name: str = ""
    human_score: float | None = None


@dataclass
class ProbeResult:
    """The outcome of one trust probe."""
    name: str
    value: float          # the headline number for this probe
    ci_low: float         # 95% bootstrap confidence interval, lower bound
    ci_high: float        # ... upper bound
    passed: bool          # did the judge clear this probe?
    detail: str           # one-line human summary
    flagged: list[str] = field(default_factory=list)  # least-trustworthy cases


@dataclass
class Scorecard:
    """The full audit result."""
    probes: list[ProbeResult]

    @property
    def grade(self) -> str:
        passed = sum(p.passed for p in self.probes)
        total = len(self.probes) or 1
        ratio = passed / total
        if ratio >= 0.9:
            return "A"
        if ratio >= 0.75:
            return "B"
        if ratio >= 0.5:
            return "C"
        if ratio >= 0.25:
            return "D"
        return "F"
