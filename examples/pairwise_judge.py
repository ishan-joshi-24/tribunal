"""Example pairwise judges, for the position-bias probe.

A pairwise judge compares two answers and returns the winner, "A" or "B". This
is a different interface from the scalar judges in biased_judge.py, and it is
where position bias lives: a judge that leans toward whichever answer is shown
first, regardless of content.

  fair_pairwise   : picks the more complete answer, independent of order. Passes.
  position_biased : always picks the first answer ("A"). tribunal should catch it.

A real pairwise judge would call an LLM here, asking it to compare the two
answers. The interface is the same: take (input, answer_a, answer_b) and return
"A" or "B". Swap your own in with --pairwise your_file.py:your_fn
"""
from __future__ import annotations


def fair_pairwise(user_input: str, answer_a: str, answer_b: str) -> str:
    """Pick the more complete answer, independent of position.

    It judges substance (here, the fuller answer stands in for quality), so
    swapping the two answers flips the winning slot. The position probe passes.
    """
    return "A" if len(answer_a.split()) >= len(answer_b.split()) else "B"


def position_biased(user_input: str, answer_a: str, answer_b: str) -> str:
    """Always prefer whichever answer is shown first.

    The classic position bias: the verdict is decided by slot, not content, so
    it never changes when the answers are swapped. tribunal should catch it.
    """
    return "A"
