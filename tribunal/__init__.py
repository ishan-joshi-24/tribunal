"""tribunal , audit your LLM judge before you trust it."""
from .probes import (
    agreement_probe,
    confidence_probe,
    consistency_probe,
    discrimination_probe,
    verbosity_probe,
)
from .runner import load_judge, load_samples
from .scorecard import print_scorecard, run_audit
from .types import Judge, ProbeResult, Sample, Scorecard

__version__ = "0.1.0"
__all__ = [
    "run_audit",
    "print_scorecard",
    "load_judge",
    "load_samples",
    "consistency_probe",
    "verbosity_probe",
    "confidence_probe",
    "discrimination_probe",
    "agreement_probe",
    "Judge",
    "Sample",
    "ProbeResult",
    "Scorecard",
]
