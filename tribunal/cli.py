"""`python -m tribunal audit <dataset.jsonl> --judge <file.py:fn>`"""
from __future__ import annotations

import argparse
import json
import sys

from .runner import load_judge, load_samples
from .scorecard import grade_meets, print_scorecard, run_audit, scorecard_to_dict


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tribunal",
        description="Audit an LLM judge for trust: consistency, verbosity/confidence bias, discrimination, position bias (optional), and (optionally) human agreement.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("audit", help="Run the trust probes against a judge.")
    p.add_argument("dataset", help="JSONL of samples the judge grades.")
    p.add_argument("--judge", required=True, help="Judge callable as 'file.py:function_name'.")
    p.add_argument("--repeats", type=int, default=5, help="Runs per sample for the consistency probe.")
    p.add_argument(
        "--pairwise",
        default=None,
        metavar="FILE:FN",
        help="Optional pairwise judge '(input, answer_a, answer_b) -> A|B' as 'file.py:function_name', to run the position-bias probe.",
    )
    p.add_argument("--json", action="store_true", help="Emit the scorecard as JSON on stdout (for CI/tooling).")
    p.add_argument(
        "--fail-under",
        choices=["A", "B", "C", "D", "F"],
        default=None,
        metavar="GRADE",
        help="Exit non-zero if the overall grade is below GRADE (e.g. B). For CI gating.",
    )

    args = parser.parse_args(argv)
    if args.command == "audit":
        samples = load_samples(args.dataset)
        judge = load_judge(args.judge)
        pairwise = load_judge(args.pairwise) if args.pairwise else None
        # Progress goes to stderr so --json stdout stays machine-parseable.
        print(f"Auditing {args.judge} over {len(samples)} samples (repeats={args.repeats})...", file=sys.stderr)
        card = run_audit(judge, samples, repeats=args.repeats, pairwise=pairwise)

        if args.json:
            print(json.dumps(scorecard_to_dict(card), indent=2))
        else:
            print_scorecard(card)

        if args.fail_under is not None and not grade_meets(card.grade, args.fail_under):
            print(
                f"FAILED: grade {card.grade} is below the required {args.fail_under}.",
                file=sys.stderr,
            )
            return 1
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
