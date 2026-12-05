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


def serialize_claim_snapshot(audit: dict, snapshot: dict, *, case_id: str, task_id: str) -> dict:
    """Serialize one observed pre-action private claim state."""
    if not is_private_claim_snapshot(audit):
        raise ValueError("invalid_claim_audit_schema")
    rnd = snapshot.get("main_can_act_from_round")
    if type(rnd) is not int or rnd < 2 or snapshot.get("delegation_round") != rnd - 1:
        raise ValueError("invalid_claim_snapshot_round")
    if any(type(node.get("observed_in_round")) is not int
           or not 1 <= node["observed_in_round"] < rnd for node in snapshot["claim_nodes"]):
        raise ValueError("claim_snapshot_future_information")
    return {
        "round_sample_id": case_id, "task_id": task_id,
        "main_can_act_from_round": rnd, "schema": CLAIM_SCHEMA,
        **{key: snapshot[key] for key in (
            "claim_nodes", "claim_states", "claim_relations",
            "claim_dependency_edges", "task_dependency_edges",
        )},
        "report_events": snapshot["returned_source_reports"],
        "transitions": snapshot["state_changes"],
        "source": "main_visible_received_reports_only", "private_only": True,
    }


def decision_claim_snapshots(audit: dict, *, case_id: str, task_id: str,
                             decision_rounds) -> list[dict]:
    """Project actual supervised decisions; never synthesize missing rounds."""
    if not is_private_claim_snapshot(audit):
        raise ValueError("invalid_claim_audit_schema")
    rounds = list(decision_rounds)
    if any(type(rnd) is not int or rnd < 1 for rnd in rounds) or len(rounds) != len(set(rounds)):
        raise ValueError("invalid_claim_decision_rounds")
    required = set(rounds) - {1}
    by_round = {}
    for snapshot in audit["rounds"]:
        rnd = snapshot.get("main_can_act_from_round")
        if type(rnd) is not int or rnd < 2 or rnd in by_round:
            raise ValueError("invalid_or_duplicate_claim_snapshot_round")
        by_round[rnd] = snapshot
    if not required <= by_round.keys():
        raise ValueError("missing_decision_claim_snapshot")
    return [serialize_claim_snapshot(audit, by_round[rnd], case_id=case_id, task_id=task_id)
            for rnd in sorted(required)]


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
