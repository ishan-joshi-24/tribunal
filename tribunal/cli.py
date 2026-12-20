"""`python -m tribunal audit <dataset.jsonl> --judge <file.py:fn>`"""
from __future__ import annotations

import argparse
import sys

from .runner import load_judge, load_samples
from .scorecard import print_scorecard, run_audit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tribunal",
        description="Audit an LLM judge for trust: consistency, verbosity bias, and discrimination.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("audit", help="Run the trust probes against a judge.")
    p.add_argument("dataset", help="JSONL of samples the judge grades.")
    p.add_argument("--judge", required=True, help="Judge callable as 'file.py:function_name'.")
    p.add_argument("--repeats", type=int, default=5, help="Runs per sample for the consistency probe.")

    args = parser.parse_args(argv)
    if args.command == "audit":
        samples = load_samples(args.dataset)
        judge = load_judge(args.judge)
        print(f"Auditing {args.judge} over {len(samples)} samples (repeats={args.repeats})...")
        card = run_audit(judge, samples, repeats=args.repeats)
        print_scorecard(card)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
