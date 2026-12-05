"""Shared JSONL reading, byte-stable hashing and atomic publication.

Durable ordered-stream checkpoints retain their separate fsync protocol.
These helpers publish by same-directory replacement; callers own writer
exclusivity and the surrounding generation/replay contract.
"""
from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path

from tqdm.auto import tqdm


def read_jsonl(
    path: Path, *, limit: int | None = None, progress: bool = False,
    desc: str | None = None,
) -> list[dict]:
    """Read UTF-8 JSON objects line by line, with optional byte progress.

    Blank lines are ignored. A limit counts records, not physical lines;
    no further records are parsed after the limit is reached.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if limit is not None and (type(limit) is not int or limit < 0):
        raise ValueError("jsonl_limit_must_be_nonnegative_integer")
    if limit == 0:
        return []
    rows = []
    with path.open("rb") as handle, tqdm(
        total=path.stat().st_size, desc=desc or f"Read {path.name}",
        unit="B", unit_scale=True, unit_divisor=1024,
        disable=not progress, mininterval=0.5, leave=False,
    ) as bar:
        for number, raw in enumerate(handle, 1):
            bar.update(len(raw))
            try:
                line = raw.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError(f"{path}:{number}: invalid_utf8") from exc
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: invalid_json") from exc
            if not isinstance(item, dict):
                raise ValueError(f"{path}:{number}: expected_json_object")
            rows.append(item)
            if limit is not None and len(rows) >= limit:
                break
    return rows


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


def ensure_generation_manifest(directory: Path, signature: dict, *, source: str,
                               compact: bool = False,
                               trailing_newline: bool = False) -> None:
    """Initialize an empty output or validate its exact current signature.

    Existing products without a manifest and mismatched signatures fail
    closed. Overwrite and exclusive access remain the caller's responsibility.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "manifest.json"
    if manifest.is_file():
        if json.loads(manifest.read_text(encoding="utf-8")) != signature:
            raise ValueError(f"{source}_resume_input_or_code_signature_mismatch")
    elif any(directory.iterdir()):
        raise ValueError(f"{source}_existing_output_without_manifest")
    else:
        write_json_atomic(manifest, signature, compact=compact,
                          trailing_newline=trailing_newline)
