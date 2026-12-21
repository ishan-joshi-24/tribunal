"""Load a dataset and a judge from the command line."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from .types import Judge, Sample


def load_samples(path: str | Path) -> list[Sample]:
    """Read a JSONL file. Each line: {"input": ..., "output": ..., "name"?: ...}."""
    samples: list[Sample] = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        human = row.get("human_score")
        samples.append(
            Sample(
                input=str(row["input"]),
                output=str(row["output"]),
                name=str(row.get("name", "")),
                human_score=float(human) if human is not None else None,
            )
        )
    if not samples:
        raise ValueError(f"No samples found in {path}")
    return samples


def load_judge(spec: str) -> Judge:
    """Load a judge callable from 'path/to/file.py:function_name'.

    The function must take (input, output) and return a numeric score.
    """
    if ":" not in spec:
        raise ValueError("Judge spec must be 'file.py:function_name'")
    file_path, func_name = spec.rsplit(":", 1)
    module_spec = importlib.util.spec_from_file_location("user_judge", file_path)
    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"Could not load {file_path}")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    judge = getattr(module, func_name, None)
    if judge is None:
        raise AttributeError(f"{file_path} has no '{func_name}'")
    return judge
