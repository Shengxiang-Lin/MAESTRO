"""Lossless readable wire encoding; never filters evidence or source facts."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json

ENCODING = "maestro.context_tables.v1"
_TABLE_FIELDS = frozenset({
    "tasks", "source_catalog", "currently_feasible_goals", "claim_nodes",
    "claim_states", "claim_relations", "claim_dependency_edges",
    "task_dependency_edges", "report_events", "transitions",
    "observable_issues", "candidate_repair_goals",
    "reference_source_facts_for_available_sources", "reference_observations",
})
_ID_FIELDS = frozenset({
    "claim_id", "report_task_id", "source_id", "source_ids", "task_id",
    "terminal_task_id", "macro_task_id", "parent_task_id", "child_task_id",
    "parent_claim_id", "child_claim_id", "observation_id", "from", "to",
    "depends_on", "descendants", "blocked_task_ids", "completed_task_ids",
    "public_conflict_blocked_task_ids", "evidence_origin_id",
    "evidence_origin_ids", "provenance_source_ids", "fact_refs",
    "supporting_claim_ids", "superseded_claim_ids", "revision_of",
    "report_sources", "cited_source_ids", "independent_origins",
})
_OPAQUE = frozenset({"value", "values", "reference_final_answer", "surface",
                     "description", "known_identifiers", "outputs", "operator_chain"})


def compact_json(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _map_ids(value, transform, key=None):
    if key in _OPAQUE:
        return value
    if isinstance(value, dict):
        return {k: _map_ids(v, transform, k) for k, v in value.items()}
    if isinstance(value, list):
        return [_map_ids(v, transform, key) for v in value]
    if key in _ID_FIELDS and isinstance(value, str):
        return transform(value)
    return value


def _all_strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _all_strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _all_strings(item)


def _encode_aliases(context):
    counts = Counter()
    def count(value):
        counts[value] += 1
        return value
    _map_ids(context, count)
    reserved = set(_all_strings(context))
    aliases, by_original = {}, {}
    for original, n in sorted(counts.items(), key=lambda kv: (-len(kv[0]) * kv[1], kv[0])):
        if len(original) < 24 or n < 3:
            continue
        alias = f"@id{len(aliases) + 1}"
        if alias in reserved:
            return context, {}
        if n * (len(original) - len(alias)) - len(original) - len(alias) - 8 < 32:
            continue
        aliases[alias] = original
        by_original[original] = alias
    return _map_ids(context, lambda v: by_original.get(v, v)), aliases


def _encode_tables(value, key=None):
    if key in _OPAQUE:
        return value
    if isinstance(value, dict):
        return {k: _encode_tables(v, k) for k, v in value.items()}
    if not isinstance(value, list):
        return value
    records = [_encode_tables(v) for v in value]
    if key not in _TABLE_FIELDS or len(records) < 2 or not all(isinstance(v, dict) for v in records):
        return records
    columns = sorted({k for row in records for k in row})
    if not columns:
        return records
    rows = [[row.get(col) for col in columns] for row in records]
    omitted = [[i, j] for i, row in enumerate(records)
               for j, col in enumerate(columns) if col not in row]
    table = {"columns": columns, "rows": rows}
    if omitted:
        table["omitted"] = omitted
    return table if len(compact_json(table)) + 16 < len(compact_json(records)) else records


def _decode_tables(value, key=None):
    if key in _OPAQUE:
        return value
    if isinstance(value, dict):
        if key in _TABLE_FIELDS and set(value) in ({"columns", "rows"}, {"columns", "rows", "omitted"}):
            missing = {tuple(pair) for pair in value.get("omitted", [])}
            return [{col: _decode_tables(cell, col) for j, (col, cell) in enumerate(zip(value["columns"], row))
                     if (i, j) not in missing} for i, row in enumerate(value["rows"])]
        return {k: _decode_tables(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [_decode_tables(v) for v in value]
    return value


def _issue(state):
    return {"subject": state.get("subject"), "attribute": state.get("attribute"),
            "status": state.get("status"), "missing_evidence": state.get("missing_evidence", [])}


def _dedup_recovery(context):
    recovery = context.get("recovery_reference")
    if not isinstance(recovery, dict):
        return
    states = context.get("observed_evidence", {}).get("claim_states", [])
    goals = context.get("scheduling_reference", {}).get("currently_feasible_goals", [])
    issues = [i for i, item in enumerate(states) if item.get("sufficient_to_accept") is False]
    repairs = [i for i, item in enumerate(goals) if item.get("kind") == "repair"]
    if recovery.get("observable_issues") == [_issue(states[i]) for i in issues]:
        recovery.pop("observable_issues")
        recovery["observable_issue_state_rows"] = issues
    if recovery.get("candidate_repair_goals") == [goals[i] for i in repairs]:
        recovery.pop("candidate_repair_goals")
        recovery["candidate_repair_goal_rows"] = repairs


def _restore_recovery(context):
    recovery = context.get("recovery_reference")
    if not isinstance(recovery, dict):
        return
    if "observable_issue_state_rows" in recovery:
        states = context["observed_evidence"]["claim_states"]
        recovery["observable_issues"] = [_issue(states[i]) for i in recovery.pop("observable_issue_state_rows")]
    if "candidate_repair_goal_rows" in recovery:
        goals = context["scheduling_reference"]["currently_feasible_goals"]
        recovery["candidate_repair_goals"] = [deepcopy(goals[i]) for i in recovery.pop("candidate_repair_goal_rows")]


def encode_context(context: dict) -> dict:
    canonical = deepcopy(context)
    _dedup_recovery(canonical)
    aliased, aliases = _encode_aliases(canonical)
    encoded = _encode_tables(aliased)
    if aliases:
        encoded["identifier_aliases"] = aliases
    encoded["encoding"] = ENCODING
    # Exact size and equality guards; fallback to canonical representation
    # if an unfamiliar structure cannot be encoded reversibly.
    if len(compact_json(encoded)) >= len(compact_json(context)):
        return context
    return encoded if decode_context(encoded) == context else context


def decode_context(wire: dict) -> dict:
    """Reference decoder for offline checks, never another model invocation."""
    if wire.get("encoding") != ENCODING:
        return deepcopy(wire)
    context = deepcopy(wire)
    context.pop("encoding")
    aliases = context.pop("identifier_aliases", {})
    context = _decode_tables(context)
    context = _map_ids(context, lambda v: aliases.get(v, v))
    _restore_recovery(context)
    return context
