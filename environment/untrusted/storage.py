"""Compact atomic persistence for Untrusted candidate journals."""
from __future__ import annotations

from pathlib import Path

from environment.persistence import write_json_atomic, write_jsonl_atomic as _atomic_jsonl


def _atomic_json(path: Path, value) -> None:
    write_json_atomic(path, value, compact=True, trailing_newline=True)
