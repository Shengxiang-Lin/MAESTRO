"""Shared reviewed-action selection and streaming JSONL input."""
from __future__ import annotations
import json
from pathlib import Path

REVIEWED_MODES = frozenset({
    "llm_reviewed", "llm_reviewed_completion", "llm_reviewed_contract_frozen",
})

def iter_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if line.strip():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f"{path}:{number}: invalid JSON") from e
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{number}: not an object")
                yield row
