"""The trust probes. Each returns a ProbeResult with a bootstrap CI."""
from __future__ import annotations

from statistics import mean, pstdev

from .perturb import add_filler, degrade
from .stats import bootstrap_ci
from .types import Judge, PASS_THRESHOLD, ProbeResult, Sample


def _label(sample: Sample, idx: int) -> str:
    return sample.name or f"case_{idx}"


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


ALL_PROBES = {
    "consistency": consistency_probe,
    "verbosity_bias": verbosity_probe,
    "discrimination": discrimination_probe,
}
