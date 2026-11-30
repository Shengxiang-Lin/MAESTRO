"""Shared byte-stable file hashing and atomic JSON/JSONL publication.

Durable ordered-stream checkpoints retain their separate fsync protocol.
These helpers publish by same-directory replacement; callers own writer
exclusivity and the surrounding generation/replay contract.
"""
from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path


def file_digest(path: Path) -> str:
    digest = sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path: Path, value, *, compact: bool = False,
                      trailing_newline: bool = False) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":")) if compact else (
        json.dumps(value, ensure_ascii=False, indent=2)
    )
    temporary.write_text(text + ("\n" if trailing_newline else ""), encoding="utf-8")
    os.replace(temporary, path)


def write_jsonl_atomic(path: Path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temporary, path)
