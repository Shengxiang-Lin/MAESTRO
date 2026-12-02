"""Shared reviewed-action selection and streaming JSONL input."""
from __future__ import annotations
import json
from pathlib import Path

REVIEWED_MODES = frozenset({
    "llm_reviewed", "llm_reviewed_completion", "llm_reviewed_contract_frozen",
})

def matching_reference_label(decision, label):
    """Bind the private target to its exact public decision, not equal action text alone."""
    return (isinstance(label, dict)
            and all(label.get(key) == decision.get(key) for key in
                    ("decision_id", "scene_id", "case_id", "reference_action")))


def require_separate_output(source, output):
    """Do not publish training artifacts inside or above the frozen source."""
    source, output = Path(source).resolve(), Path(output).resolve()
    if output == source or source in output.parents or output in source.parents:
        raise ValueError("output_must_not_overlap_unified")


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
