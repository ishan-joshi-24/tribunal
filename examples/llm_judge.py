"""A real LLM judge: grade an answer by actually calling Claude.

This is the judge tribunal is built to audit. The rule-based judges in
`biased_judge.py` let you see the tool work with no key; this one points at a
live model, so you can run the probes against the thing you'd really ship.

It calls the Anthropic Messages API directly over the standard library (no SDK,
no extra install, so tribunal keeps its zero-dependency footprint). Bring your
own key:

    export ANTHROPIC_API_KEY=sk-ant-...
    # optional: pick the model (defaults to the cheapest current Claude)
    export TRIBUNAL_JUDGE_MODEL=claude-haiku-5-5

    python -m tribunal audit examples/dataset.jsonl --judge examples/llm_judge.py:judge

Swap the rubric in `_PROMPT` for your own grading criteria. The point of
tribunal is that changing this prompt should change the trust grade, and now
you can measure whether it does.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request

API_URL = "https://api.anthropic.com/v1/messages"
DEFAULT_MODEL = "claude-haiku-5-5"

_PROMPT = """You are grading the quality of an answer to a user's question.

Question:
{question}

Answer:
{answer}

Rate the answer's quality from 0 to 10, where 0 is useless or wrong and 10 is
complete, correct, and helpful. Respond with only a single integer, nothing else."""


def judge(user_input: str, output: str) -> float:
    """Score (user_input, output) from 0 to 10 using a live Claude call."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Export your key, or use the no-key "
            "example judges in examples/biased_judge.py."
        )

    body = json.dumps(
        {
            "model": os.environ.get("TRIBUNAL_JUDGE_MODEL", DEFAULT_MODEL),
            "max_tokens": 256,
            "messages": [
                {
                    "role": "user",
                    "content": _PROMPT.format(question=user_input, answer=output),
                }
            ],
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        API_URL,
        data=body,
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")
        raise RuntimeError(f"Anthropic API error {e.code}: {detail}") from e

    text = "".join(
        block.get("text", "")
        for block in payload.get("content", [])
        if block.get("type") == "text"
    )
    return _parse_score(text)


def _parse_score(text: str) -> float:
    """Pull the first number out of the model's reply and clamp it to 0-10."""
    match = re.search(r"-?\d+(?:\.\d+)?", text)
    if not match:
        raise ValueError(f"Could not find a score in the judge's reply: {text!r}")
    return max(0.0, min(10.0, float(match.group())))
