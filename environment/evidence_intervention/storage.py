"""Intervention journal persistence and source-signed generation manifests."""
from __future__ import annotations

from pathlib import Path

from environment.persistence import file_digest, write_json_atomic, write_jsonl_atomic as _atomic_jsonl
from environment.evidence_semantics.policy import SEMANTICS_VERSION
from environment.generation_manifest import source_fingerprints


def _atomic_json(path: Path, value) -> None:
    write_json_atomic(path, value, compact=True, trailing_newline=True)


def generation_signature(inputs: tuple[Path, ...], settings: dict) -> dict:
    """Fingerprint the source files and frozen inputs for journal resume."""
    return {
        "version": "maestro.untrusted.single_turn_v1",
        "decision_semantics_version": SEMANTICS_VERSION,
        "input_sha256": [file_digest(path) for path in inputs],
        "source_code_sha256": source_fingerprints("intervention"),
        "settings": settings,
    }
