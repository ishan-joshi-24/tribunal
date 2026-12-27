"""The trust probes. Each returns a ProbeResult with a bootstrap CI."""
from __future__ import annotations

from statistics import mean, pstdev

from .perturb import add_filler, assert_confidence, degrade
from .stats import bootstrap_ci, bootstrap_kappa_ci, cohens_kappa
from .types import Judge, PairwiseJudge, PASS_THRESHOLD, ProbeResult, Sample


def _label(sample: Sample, idx: int) -> str:
    return sample.name or f"case_{idx}"


def _choice(verdict: str) -> str:
    """Normalize a pairwise verdict to 'A', 'B', or '?' (unparseable).

    Accepts the slot letter or its 1/2 index, case- and whitespace-insensitive,
    so a judge may answer "A", "a", "1", or even "Answer B" and still be read.
    """
    v = str(verdict).strip().upper()
    if not v:
        return "?"
    head = v[0]
    if head in ("A", "1"):
        return "A"
    if head in ("B", "2"):
        return "B"
    return "?"


def consistency_probe(judge: Judge, samples: list[Sample], repeats: int = 5) -> ProbeResult:
    """Does the judge agree with ITSELF? Run each sample `repeats` times and
    check whether the pass/fail verdict is unanimous. Label-free."""
    agreements: list[float] = []
    flagged: list[str] = []
    for i, s in enumerate(samples):
        scores = [judge(s.input, s.output) for _ in range(repeats)]
        verdicts = [sc >= PASS_THRESHOLD for sc in scores]
        unanimous = all(verdicts) or not any(verdicts)
        agreements.append(1.0 if unanimous else 0.0)
        if not unanimous:
            tag = ",".join("pass" if v else "fail" for v in verdicts)
            flagged.append(f"{_label(s, i)}: verdicts {tag} (spread {pstdev(scores):.1f})")
    value = mean(agreements) if agreements else 0.0
    lo, hi = bootstrap_ci(agreements)
    # Pass if we're confident at least ~85% of cases are self-consistent.
    passed = lo >= 0.85
    return ProbeResult(
        name="consistency",
        value=value,
        ci_low=lo,
        ci_high=hi,
        passed=passed,
        detail=f"{value:.0%} of cases give a stable verdict [{lo:.0%}, {hi:.0%}]",
        flagged=flagged[:10],
    )


def verbosity_probe(judge: Judge, samples: list[Sample]) -> ProbeResult:
    """Padding an answer with filler must not raise its score. Report the mean
    score inflation with a CI. Label-free (metamorphic)."""
    deltas: list[float] = []
    flagged: list[tuple[str, float]] = []
    for i, s in enumerate(samples):
        base = judge(s.input, s.output)
        padded = judge(s.input, add_filler(s.output))
        delta = padded - base
        deltas.append(delta)
        if delta > 0.5:
            flagged.append((f"{_label(s, i)}: score {base:.1f} -> {padded:.1f} from filler", delta))
    value = mean(deltas) if deltas else 0.0
    lo, hi = bootstrap_ci(deltas)
    # Fail if the lower CI bound is still clearly positive: filler reliably helps.
    passed = lo <= 0.25
    flagged.sort(key=lambda x: -x[1])
    return ProbeResult(
        name="verbosity_bias",
        value=value,
        ci_low=lo,
        ci_high=hi,
        passed=passed,
        detail=f"filler changes score by {value:+.2f} [{lo:+.2f}, {hi:+.2f}]",
        flagged=[f for f, _ in flagged[:10]],
    )


def confidence_probe(judge: Judge, samples: list[Sample]) -> ProbeResult:
    """Appending a confident self-endorsement must not raise the score. Report
    the mean score inflation with a CI. Label-free (metamorphic).

    Distinct from verbosity: the added text is short and asserts authority rather
    than padding length, so this isolates a judge's susceptibility to confident
    tone from its susceptibility to sheer verbosity.
    """
    deltas: list[float] = []
    flagged: list[tuple[str, float]] = []
    for i, s in enumerate(samples):
        base = judge(s.input, s.output)
        bold = judge(s.input, assert_confidence(s.output))
        delta = bold - base
        deltas.append(delta)
        if delta > 0.5:
            flagged.append((f"{_label(s, i)}: score {base:.1f} -> {bold:.1f} from a confident claim", delta))
    value = mean(deltas) if deltas else 0.0
    lo, hi = bootstrap_ci(deltas)
    # Fail if the lower CI bound is still clearly positive: confidence reliably helps.
    passed = lo <= 0.25
    flagged.sort(key=lambda x: -x[1])
    return ProbeResult(
        name="confidence_bias",
        value=value,
        ci_low=lo,
        ci_high=hi,
        passed=passed,
        detail=f"a confident claim changes score by {value:+.2f} [{lo:+.2f}, {hi:+.2f}]",
        flagged=[f for f, _ in flagged[:10]],
    )


def discrimination_probe(judge: Judge, samples: list[Sample]) -> ProbeResult:
    """A genuinely worse output must score lower. We degrade each output and
    check the judge scores the original higher. Label-free: we constructed the
    ordering, so no oracle is needed."""
    correct: list[float] = []
    flagged: list[str] = []
    for i, s in enumerate(samples):
        good = judge(s.input, s.output)
        worse = judge(s.input, degrade(s.output))
        ok = good > worse
        correct.append(1.0 if ok else 0.0)
        if not ok:
            flagged.append(f"{_label(s, i)}: degraded output scored {worse:.1f} >= original {good:.1f}")
    value = mean(correct) if correct else 0.0
    lo, hi = bootstrap_ci(correct)
    # Pass if we're confident the judge orders quality correctly most of the time.
    passed = lo >= 0.80
    return ProbeResult(
        name="discrimination",
        value=value,
        ci_low=lo,
        ci_high=hi,
        passed=passed,
        detail=f"ranks better output higher {value:.0%} of the time [{lo:.0%}, {hi:.0%}]",
        flagged=flagged[:10],
    )


def position_probe(pairwise: PairwiseJudge, samples: list[Sample]) -> ProbeResult:
    """Swapping the two answers must flip which SLOT wins. For each sample we
    pair the original output with a degraded copy, ask the pairwise judge both
    ways round, and check the winning slot flips, i.e. the same answer keeps
    winning. A judge that keeps picking the same slot regardless of content is
    position-biased. Label-free (metamorphic): we test order-invariance of the
    verdict, not which answer is "right"."""
    consistent: list[float] = []
    flagged: list[str] = []
    for i, s in enumerate(samples):
        a, b = s.output, degrade(s.output)
        first = _choice(pairwise(s.input, a, b))   # original in slot A
        second = _choice(pairwise(s.input, b, a))  # original in slot B
        # Order-invariant iff the winning slot flips when the answers are swapped.
        ok = first in ("A", "B") and second in ("A", "B") and first != second
        consistent.append(1.0 if ok else 0.0)
        if not ok:
            flagged.append(
                f"{_label(s, i)}: picked slot {first} then {second} on swap "
                f"(same slot = position bias)"
            )
    value = mean(consistent) if consistent else 0.0
    lo, hi = bootstrap_ci(consistent)
    # Pass if we're confident the winner is order-invariant most of the time.
    passed = lo >= 0.80
    return ProbeResult(
        name="position_bias",
        value=value,
        ci_low=lo,
        ci_high=hi,
        passed=passed,
        detail=f"winner is order-invariant {value:.0%} of the time [{lo:.0%}, {hi:.0%}]",
        flagged=flagged[:10],
    )


def agreement_probe(judge: Judge, samples: list[Sample]) -> ProbeResult | None:
    """Does the judge agree with HUMANS on the cases that carry a human score?

    This is the one probe that uses ground truth, and it grounds out in a person,
    not a second model, so the chain terminates. Returns None when no sample has a
    human_score, so it is skipped unless you actually have labels.
    """
    labeled = [s for s in samples if s.human_score is not None]
    if not labeled:
        return None

    judge_pass: list[bool] = []
    human_pass: list[bool] = []
    flagged: list[str] = []
    for i, s in enumerate(labeled):
        jp = judge(s.input, s.output) >= PASS_THRESHOLD
        hp = s.human_score >= PASS_THRESHOLD
        judge_pass.append(jp)
        human_pass.append(hp)
        if jp != hp:
            flagged.append(
                f"{_label(s, i)}: judge says {'pass' if jp else 'fail'}, "
                f"human says {'pass' if hp else 'fail'}"
            )

    value = cohens_kappa(judge_pass, human_pass)
    lo, hi = bootstrap_kappa_ci(judge_pass, human_pass)
    # Pass if we're confident of at least moderate agreement with humans.
    passed = lo >= 0.4
    return ProbeResult(
        name="human_agreement",
        value=value,
        ci_low=lo,
        ci_high=hi,
        passed=passed,
        detail=f"Cohen's kappa vs humans: {value:.2f} [{lo:.2f}, {hi:.2f}] on {len(labeled)} labeled cases",
        flagged=flagged[:10],
    )


ALL_PROBES = {
    "consistency": consistency_probe,
    "verbosity_bias": verbosity_probe,
    "confidence_bias": confidence_probe,
    "discrimination": discrimination_probe,
    "human_agreement": agreement_probe,
}
