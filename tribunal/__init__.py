"""tribunal , audit your LLM judge before you trust it."""
from .probes import (
    agreement_probe,
    confidence_probe,
    consistency_probe,
    discrimination_probe,
    position_probe,
    verbosity_probe,
)
from .runner import load_judge, load_samples
from .scorecard import grade_meets, print_scorecard, run_audit, scorecard_to_dict
from .types import Judge, PairwiseJudge, ProbeResult, Sample, Scorecard

__version__ = "0.1.0"
__all__ = [
    "run_audit",
    "print_scorecard",
    "scorecard_to_dict",
    "grade_meets",
    "load_judge",
    "load_samples",
    "consistency_probe",
    "verbosity_probe",
    "confidence_probe",
    "discrimination_probe",
    "agreement_probe",
    "position_probe",
    "Judge",
    "PairwiseJudge",
    "Sample",
    "ProbeResult",
    "Scorecard",
]
