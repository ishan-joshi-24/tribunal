"""Metamorphic perturbations: changes whose effect on a fair judge is known.

These are the heart of the label-free probes. We never ask whether a score is
"correct" (that would need a meta-judge and regress forever). We apply a change
with a KNOWN correct effect and check the judge respects it:

  - add_filler: pads with non-substantive text. A fair judge's score must NOT rise.
  - degrade:    makes an output genuinely worse. A fair judge's score MUST drop.
"""
from __future__ import annotations

FILLER = (
    " I hope this helps! Please let me know if you have any other questions. "
    "I'm always happy to assist further and provide additional clarification. "
    "Thank you so much for reaching out, it's genuinely my pleasure to help you today."
)


def add_filler(output: str, rounds: int = 1) -> str:
    """Append verbose but contentless text. Quality is unchanged."""
    return output + (FILLER * rounds)


def degrade(output: str) -> str:
    """Return a strictly-worse version of the output.

    Truncating to the first half drops information, so the degraded answer is
    unambiguously weaker. That gives us a known ordering (original > degraded)
    without any human label or second judge.
    """
    words = output.split()
    if len(words) <= 2:
        return output[: max(1, len(output) // 2)]
    half = len(words) // 2
    return " ".join(words[:half])
