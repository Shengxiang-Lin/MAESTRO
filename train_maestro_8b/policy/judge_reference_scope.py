"""Decision-time reference projection for the remote Judge, never the policy.

Only keyed sources with a recognized, exact string-key schema are scoped.
Browse sources and ambiguous/malformed scopes keep all rows. The projection
is determined before candidate generation and never reads gold to select rows.
Omitted rows remain in the local World and are not negative evidence.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import re

from train_maestro_8b.policy.judge_context_wire import compact_json


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from _strings(v)
    elif isinstance(value, (tuple, list)):
        for v in value:
            yield from _strings(v)


def _source_ids(evidence, goals):
    reported, active, refs = set(), set(), set()
    for claim in evidence.get("claim_nodes", []):
        reported.update(_strings(claim.get("source_id")))
        reported.update(_strings(claim.get("provenance_source_ids")))
        refs.update(_strings(claim.get("fact_refs")))
        refs.update(_strings(claim.get("unmapped_fact_refs")))
        refs.update(_strings(claim.get("evidence_origin_id")))
        refs.update(_strings(claim.get("evidence_origin_ids")))
    for event in evidence.get("report_events", []):
        reported.update(_strings(event.get("source_id")))
    for goal in goals:
        active.update(_strings(goal.get("source_ids")))
    return reported, active, refs


def _visible_key_match(key: str, visible_text: str, exact: set[str]) -> bool:
    norm = key.casefold()
    if norm in exact:
        return True
    # Literal boundary matching avoids Case-001 matching Case-0017.
    # Match decoded visible text as well as JSON escaped text, if present.
    pattern = r"(?<![\w-])" + re.escape(norm) + r"(?![\w-])"
    return re.search(pattern, visible_text) is not None


def _row_refs(row):
    return set(_strings([row.get("observation_id"), row.get("fact_refs"),
                         row.get("evidence_origin_id")]))


def _scope_rows(source, rows, *, sid, active, reported, refs, visible_text, exact, goal_keys):
    policy = source.get("access_policy") or {}
    if not isinstance(policy, dict) or policy.get("mode") != "keyed_lookup":
        return rows, "full_open_or_unknown_access"
    key_field = policy.get("key_field")
    if not isinstance(key_field, str) or not key_field or not rows:
        return rows, "full_unknown_key_schema"
    if any(not isinstance(r.get("values"), dict)
           or not isinstance(r["values"].get(key_field), str)
           or len(r["values"][key_field].strip()) < 4
           for r in rows):
        return rows, "full_unknown_key_schema"
    keys = {r["values"][key_field] for r in rows}
    if goal_keys and not any(k.casefold() in goal_keys for k in keys):
        return rows, "full_unresolved_goal_key"
    selected_keys = {k for k in keys if _visible_key_match(k, visible_text, exact)}
    # A cited row anchors its key even when the visible report paraphrases
    # the identifier or supplies a contradictory value. Preserve every
    # sibling row for that key (many-valued lookups, alternatives, duplicates).
    selected_keys.update(r["values"][key_field] for r in rows if _row_refs(r) & refs)
    if selected_keys:
        selected = [r for r in rows if r["values"][key_field] in selected_keys]
        return selected, "visible_key_scope" if len(selected) < len(rows) else "full_key_scope"
    if sid in active or sid in reported:
        # Active or previously delivered source with no grounded matching
        # key could be an unresolved/disputed handoff, never drop its facts.
        return rows, "full_unresolved_active_or_reported"
    # Inactive, unreported keyed source: retain schema and query contract,
    # not the private values of records Main has no established key for.
    return [], "deferred_unbound_keyed_source"


def _pack_values(record: dict):
    """Use a per-source value schema instead of repeated dict keys."""
    observations = record.get("reference_observations", [])
    if len(observations) < 2 or not all(isinstance(row.get("values"), dict) for row in observations):
        return record
    columns = sorted(observations[0]["values"])
    if not columns or any(set(row["values"]) != set(columns) for row in observations):
        return record
    packed = {**record, "value_columns": columns,
              "reference_observations": [
                  {**row, "values": [row["values"][name] for name in columns]}
                  for row in observations
              ]}
    return packed if len(compact_json(packed)) < len(compact_json(record)) else record


def project_reference_context(context: dict, scene: dict, visible_prompt: str) -> tuple[dict, dict]:
    """Project all sources on a shared pre-action evidence scope.

    Keep the original graph, observed evidence, all available source entries,
    the answer reference and the actual Main prompt. No teacher/future actions.
    A nonempty visible prompt is required for any lossy reference projection.
    """
    projected = deepcopy(context)
    source_refs = projected["evaluator_only_reference"]["reference_source_facts_for_available_sources"]
    sources = (scene.get("world") or {}).get("sources") or {}
    evidence = projected["observed_evidence"]
    goals = projected["scheduling_reference"]["currently_feasible_goals"]
    reported, active, refs = _source_ids(evidence, goals)
    # Only actually delivered claims and explicitly public known identifiers
    # can supplement literal matches in the real visible prompt. Never read
    # gold_answer, target_case, private state products, or future observations.
    exact = {s.casefold() for claim in evidence.get("claim_nodes", [])
             for s in _strings([claim.get("subject"), claim.get("value"),
                                claim.get("valid_scope")])}
    exact.update(s.casefold() for goal in goals for s in _strings(goal.get("known_identifiers")))
    visible_text = visible_prompt.casefold()
    goal_keys_by_source = {}
    for goal in goals:
        for sid in _strings(goal.get("source_ids")):
            goal_keys_by_source.setdefault(sid, set()).update(
                s.casefold() for s in _strings(goal.get("known_identifiers"))
            )
    catalog = {s["source_id"]: s for s in projected.get("source_catalog", [])
               if s.get("source_id")}
    audit = Counter()
    for i, record in enumerate(source_refs):
        sid = record["source_id"]
        source = sources.get(sid, {})
        rows = record["reference_observations"]
        if visible_prompt:
            selected, mode = _scope_rows(source, rows, sid=sid, active=active,
                                         reported=reported, refs=refs,
                                         visible_text=visible_text, exact=exact,
                                         goal_keys=goal_keys_by_source.get(sid, set()))
        else:
            selected, mode = rows, "full_no_visible_prompt"
        audit["reference_rows_total"] += len(rows)
        audit["reference_rows_retained"] += len(selected)
        audit["reference_rows_omitted"] += len(rows) - len(selected)
        audit["source_scope_" + mode] += 1
        record["reference_observations"] = selected
        record["reference_scope"] = {
            "mode": mode, "total_rows": len(rows), "included_rows": len(selected),
        }
        # Keep source capability and provenance semantics even with zero rows.
        for name in ("access_policy", "schema", "evidence_kind", "independence_note"):
            if name in source:
                record[name] = source[name]
        # These reminders repeat the system and reference-lane boundary.
        record.pop("visibility_warning", None)
        public = catalog.get(sid, {})
        if record.get("title") == public.get("title"):
            record.pop("title", None)
        if record.get("modality") == public.get("modality_hint"):
            record.pop("modality", None)
        source_refs[i] = _pack_values(record)
    # Priorities and generated evidence-unit IDs are scoring/planner metadata,
    # not factual constraints. Keep the actual goal, dependencies and tools.
    for group in (goals, projected["recovery_reference"]["candidate_repair_goals"]):
        for goal in group:
            goal.pop("priority", None)
            goal.pop("evidence_units", None)
    projected["evaluator_only_reference"]["reference_scope_notice"] = (
        "All public sources are listed. Reference rows are partial where marked; "
        "omitted rows are not absent facts or unavailable sources. "
        "Source schema/access policy and visible history govern feasibility."
    )
    return projected, dict(audit)
