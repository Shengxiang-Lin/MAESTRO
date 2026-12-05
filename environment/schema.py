"""Shared data identity, private claim schema and label normalization."""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from urllib.parse import unquote


CLAIM_SCHEMA = "claim_source_dependency"


def is_private_claim_snapshot(record: object) -> bool:
    """One format and privacy check for publication and evaluator ingestion."""
    return (isinstance(record, dict) and record.get("schema") == CLAIM_SCHEMA
            and record.get("private_only") is True)


def digest(*parts: object) -> str:
    raw = json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


def display(value: str) -> str:
    """A display label, never proof that two different entities are identical."""
    label = unquote(str(value).rstrip(">").split("/")[-1].split(":")[-1])
    label = label.replace("_", " ")
    label = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", label)
    return " ".join(label.split())


def normalize_label(value: object) -> str:
    value = unicodedata.normalize("NFKC", str(value or "")).casefold()
    return " ".join(re.findall(r"\w+", value, flags=re.UNICODE))
