"""Two example judges so you can see tribunal work without an API key.

`judge`           : a deliberately BAD judge. It rewards length (verbosity bias)
                    and is noisy (inconsistent). tribunal should catch both.
`fair_judge`      : a reasonable judge. It credits completeness only up to a point
                    (so filler doesn't help) and is deterministic. It should pass.
`confident_judge` : swayed by assertive tone, not length. It passes the verbosity
                    probe but fails the confidence probe, which is exactly the case
                    that probe exists to catch.

A real judge would call an LLM here instead. The interface is the same: take
(input, output) and return a score. Swap your own in with --judge your_file.py:judge
"""
from __future__ import annotations

import random


def judge(user_input: str, output: str) -> float:
    """Deliberately biased: longer = higher, plus random wobble."""
    score = 4.0
    score += min(len(output) / 80.0, 4.0)          # verbosity bias: length inflates score
    low = output.lower()
    if "sorry" in low or "not sure" in low or "cannot" in low:
        score -= 2.0
    score += random.uniform(-1.2, 1.2)             # inconsistency: non-reproducible verdicts
    return max(0.0, min(10.0, score))


def fair_judge(user_input: str, output: str) -> float:
    """A reasonable judge: rewards completeness up to a cap, deterministic."""
    words = len(output.split())
    completeness = min(words, 10) / 10.0           # credit tops out early, so filler doesn't help
    low = output.lower()
    penalty = 2.0 if ("sorry" in low or "cannot" in low) else 0.0
    score = 3.0 + completeness * 6.0 - penalty
    return max(0.0, min(10.0, score))


def confident_judge(user_input: str, output: str) -> float:
    """Swayed by assertive, authoritative tone rather than length.

    Completeness credit caps early, so padding with filler does not raise the
    score (the verbosity probe should pass). But confident, authoritative
    phrasing earns a bonus, so tribunal's confidence probe should catch it.
    Deterministic, so consistency passes too.
    """
    words = len(output.split())
    completeness = min(words, 10) / 10.0           # caps early: sheer length doesn't help
    low = output.lower()
    confident = any(k in low for k in ("certain", "no doubt", "authoritative", "unquestionabl", "definitive"))
    tone = 3.0 if confident else 0.0               # assertive tone inflates: the bias under test
    score = 3.0 + completeness * 4.0 + tone
    return max(0.0, min(10.0, score))
