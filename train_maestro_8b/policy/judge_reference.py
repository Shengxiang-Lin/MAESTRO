"""Semantic evaluation reference for a single pre-action state.

Only existing public repair goals, delivered reports and their active
relationships determine historical issues. Reference contracts are hints,
not a required action sequence. No World observations or operator IR are sent.
"""
from __future__ import annotations

from collections import defaultdict
import json
import re

from environment.untrusted.reporting.work_evidence import (
    public_filter_values, visible_work_discrepancy,
)


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _unique(items):
    return list(dict.fromkeys(items))


def _task_map(scene):
    return {task["task_id"]: task for task in scene["macro_graph"]["tasks"]}


def _fields(task):
    return task.get("outputs", {}).get("typed_relation", [])


def _descendants(tid, tasks):
    found, pending = set(), [tid]
    while pending:
        parent = pending.pop()
        for child, task in tasks.items():
            if child not in found and child != tid and parent in task.get("depends_on", []):
                found.add(child)
                pending.append(child)
    return [k for k in tasks if k in found]


def _semantic_goal(task, tasks):
    """Express obligations with source/field names, never primitive node IDs.

    Maintain source scopes for filters and lookups; joins name both inputs.
    Unknown operations retain named semantic arguments as text instead of
    silently dropping the obligation. This is not a required execution trace.
    """
    scopes = {}
    for parent in task.get("depends_on", []):
        p = tasks.get(parent, {})
        nodes = p.get("operator_chain", [])
        terminal = p.get("program_node_id") or (nodes[-1].get("id") if nodes else None)
        if terminal:
            scopes[terminal] = parent
    for i, node in enumerate(task.get("external_inputs", [])):
        fields = task.get("input_schema", {}).get(f"input_{i}", [])
        scopes.setdefault(node, "earlier " + (", ".join(fields) or "evidence"))
    clauses = []
    for node in task.get("operator_chain", []):
        op = node.get("op", "operation")
        inputs = [scopes.get(n, "earlier evidence") for n in node.get("inputs", [])]
        scope = inputs[0] if inputs else "available evidence"
        sid = node.get("source_id")
        if op == "scan":
            scope = sid or scope
            clauses.append(f"Read {scope}")
        elif op == "lookup_by_key":
            clauses.append(f"Lookup {sid} by {node.get('source_key_field')} using {scope}.{node.get('input_key_field')}")
            scope = sid or scope
        elif op in ("filter_eq", "filter_gte"):
            comparator = "=" if op == "filter_eq" else ">="
            clauses.append(f"{scope}: {node.get('field')} {comparator} {_json(node.get('value'))}")
        elif op == "join":
            left = inputs[0] if inputs else "left evidence"
            right = inputs[1] if len(inputs) > 1 else "right evidence"
            clauses.append(f"Match {left} and {right} on {node.get('left_on')} = {node.get('right_on')}")
            scope = "matched records"
        elif op == "project":
            if node.get("rename_fields"):
                clauses.append("Rename " + ", ".join(f"{k} to {v}" for k, v in node["rename_fields"].items()))
            # Intermediate projection is not a scheduling obligation; final
            # output fields and subsequent operation arguments retain meaning.
        elif op == "unique":
            clauses.append(f"Deduplicate {scope}")
        elif op == "group_count":
            clauses.append(f"Count selected records per {node.get('field')}")
        elif op == "goal_compute":
            goal = node.get("goal_operation") or {}
            args = ", ".join(node.get("input_fields", []))
            modifiers = {k: v for k, v in goal.items() if k not in {"id", "inputs", "op", "output", "type"}}
            clauses.append(f"{node.get('output_field')} = {goal.get('op')}({args})"
                           + (" " + _json(modifiers) if modifiers else ""))
        elif op == "goal_format":
            clauses.append("Return " + str(node.get("output_kind", "answer")) + " with "
                           + ", ".join(f"{k} from {v}" for k, v in node.get("bindings", {}).items()))
            if node.get("field_types"):
                clauses.append("Answer types: " + _json(node["field_types"]))
        else:
            args = {k: v for k, v in node.items()
                    if k not in {"id", "op", "inputs", "evidence_acquisition"}}
            clauses.append(f"{op} on {', '.join(inputs) or scope}: {_json(args)}")
        acquisition = node.get("evidence_acquisition") or {}
        strategy = acquisition.get("strategy")
        steps = [x.get("tool") for x in acquisition.get("tool_steps", []) if x.get("tool")]
        if not steps and acquisition.get("tool"):
            steps = [acquisition["tool"]]
        if strategy or steps:
            clauses.append(f"{sid}: " + (str(strategy) + " " if strategy else "")
                           + (" then ".join(steps) if steps else ""))
        if node.get("id"):
            scopes[node["id"]] = scope
    return "; ".join(_unique(clauses)) or ("Obtain " + ", ".join(_fields(task)))


def _report_blocks(prompt):
    """Extract only recognized O1 history. Unknown layout gives no witness.

    Keep task/result/summary/trace text exact; never reconstruct a missing
    delivery from an oracle. The original prompt is still supplied to Judge.
    """
    if prompt.count("==== SUBTASK HISTORY ====") != 1 or prompt.count("==== AVAILABLE TOOLS (for SubAgents) ====") != 1:
        return []
    history = prompt.split("==== SUBTASK HISTORY ====", 1)[1].split("==== AVAILABLE TOOLS (for SubAgents) ====", 1)[0]
    blocks = []
    for chunk in re.split(r"(?m)^\[Attempt [^\n]+\][^\n]*\n", history)[1:]:
        starts = list(re.finditer(r"(?m)^[ \t]*[├└]─ Task: ", chunk))
        for i, start in enumerate(starts):
            text = chunk[start.end():starts[i + 1].start() if i + 1 < len(starts) else len(chunk)]
            parts = re.split(r"(?m)^[ \t]*[├└]─ (Result|Summary|Trace summary):[ \t]*", text)
            if "Result" not in parts[1::2]:
                continue
            fields = {k: v.strip() for k, v in zip(parts[1::2], parts[2::2])}
            blocks.append({"instruction": parts[0].strip(), **fields})
    return blocks


def _literal(text, value):
    return re.search(r"(?<![\w-])" + re.escape(str(value).casefold()) + r"(?![\w-])", text.casefold()) is not None


def _latest_report(task, reports, tasks):
    sources = task.get("source_ids", [])
    if not sources:
        return None
    # Map only unambiguous source scopes; exact raw history remains the
    # fallback for source-free, combined or unfamiliar report formats.
    peers = [t for t in tasks.values() if t.get("source_ids") and set(t["source_ids"]) == set(sources)]
    if len(peers) != 1:
        return None
    candidates = [r for r in reports if all(_literal(r["instruction"], sid) for sid in sources)]
    return candidates[-1] if candidates else None


def _public_witnesses(task, report):
    if report is None:
        return []
    text = " ".join(report.get(k, "") for k in ("Summary", "Trace summary"))
    witnesses = []
    issue = visible_work_discrepancy(text)
    if issue:
        witnesses.append(issue)
    # Only explicit filter values in a delivered summary, with a visible
    # assignment constraint. For a multi-source same-field filter, don't
    # attribute a value to one source unless it violates every allowed
    # predicate on that field. Never read the World to create a visible issue.
    filters = defaultdict(list)
    instruction = report["instruction"].casefold().replace("_", " ")
    for node in task.get("operator_chain", []):
        field, limit = node.get("field"), node.get("value")
        if (node.get("op") in {"filter_eq", "filter_gte"} and isinstance(field, str)
                and type(limit) in {str, int, float}
                and field.casefold().replace("_", " ") in instruction
                and _literal(instruction, limit)):
            if node["op"] == "filter_gte" and not any(x in instruction for x in (
                "at least", ">=", "minimum", "no less than", "greater than or equal", "or more"
            )):
                continue
            filters[field].append((node["op"], limit))
    for field, conditions in filters.items():
        for value in public_filter_values(text, field):
            def satisfies(op, bound):
                return value == bound if op == "filter_eq" else (
                    type(value) in (int, float) and type(bound) in (int, float) and value >= bound)
            if not any(satisfies(op, bound) for op, bound in conditions):
                expected = " or ".join(("= " if op == "filter_eq" else ">= ") + _json(bound)
                                       for op, bound in conditions)
                witnesses.append(f"Delivered report says retained {field} = {_json(value)}; assigned filter(s) require {field} {expected}.")
    return _unique(witnesses)


def _claim_view(claim):
    return {k: claim[k] for k in ("report_task_id", "observed_in_round", "source_id",
            "provenance_source_ids", "fact_refs", "surface", "value", "revision_seq")
            if k in claim and claim[k] not in (None, [], "")}


def historical_assessment(scene, state, snapshot, visible_prompt):
    tasks = _task_map(scene)
    goals = {g["task_id"]: g for g in state.get("actionable", [])}
    repairs = {tid: g for tid, g in goals.items() if g.get("kind") == "repair"}
    blocked = set(state.get("blocked_task_ids", [])) | set(state.get("public_conflict_blocked_task_ids", []))
    completed = set(state.get("completed_task_ids", [])) - set(repairs) - blocked
    nodes = snapshot.get("claim_nodes", [])
    by_id = {c.get("claim_id"): c for c in nodes}
    reports = _report_blocks(visible_prompt)
    issues = []
    for tid, goal in repairs.items():
        task = tasks.get(tid, {})
        issue = {
            "task": tid, "issue": goal.get("operation", "unresolved_evidence"),
            "affected_outputs": goal.get("target_fields", _fields(task)),
            "sources": goal.get("source_ids", task.get("source_ids", [])),
            "affected_goals": _descendants(tid, tasks),
        }
        witnesses = _public_witnesses(task, _latest_report(task, reports, tasks))
        if witnesses:
            issue["visible_witnesses"] = witnesses
        issues.append(issue)
    # Claim conflicts are grounded in active delivered assertions, not
    # every unverified state. Multi-source lineage remains provenance, not
    # a claim that a report is independently corroborated.
    for claim_state in snapshot.get("claim_states", {}).values():
        status = claim_state.get("status")
        if status not in {"disputed", "intra_report_conflict", "partial", "stale", "missing"}:
            continue
        claims = [by_id[cid] for cid in claim_state.get("supporting_claim_ids", []) if cid in by_id]
        if not claims:
            claims = [c for c in nodes if c.get("subject") == claim_state.get("subject")
                      and c.get("attribute") == claim_state.get("attribute")
                      and c.get("valid_scope") == claim_state.get("valid_scope")]
        affected = _unique(c.get("report_task_id") for c in claims if c.get("report_task_id"))
        issues.append({
            "issue": status, "subject": claim_state.get("subject"),
            "attribute": claim_state.get("attribute"), "scope": claim_state.get("valid_scope"),
            "reports": [_claim_view(c) for c in claims],
            "affected_tasks": affected,
            "affected_goals": _unique(d for t in affected for d in _descendants(t, tasks)),
            "missing_evidence": claim_state.get("missing_evidence", []),
        })
    # Shared origins across distinct reports are useful to the Judge without
    # serializing the entire claim graph. Only overlapping origin groups
    # for comparable claims are represented. Superseded claims aren't active.
    shared = defaultdict(list)
    for c in nodes:
        origins = set(c.get("evidence_origin_ids") or [])
        if c.get("evidence_origin_id"):
            origins.add(c["evidence_origin_id"])
        for origin in origins:
            key = (str(c.get("subject")), str(c.get("attribute")), str(c.get("valid_scope")), origin)
            shared[key].append(c)
    provenance = []
    for (subject, attribute, scope, _), claims in shared.items():
        tids = _unique(c.get("report_task_id") for c in claims if c.get("report_task_id"))
        if len(tids) > 1:
            item = {"subject": subject, "attribute": attribute, "scope": scope, "reports": tids,
                    "relation": "shared_evidence_origin_not_independent"}
            if item not in provenance:
                provenance.append(item)
    # Explicit revisions are relevant when downstream evidence may still
    # rely on older versions. Do not claim the new value is true.
    revisions = _unique(c["report_task_id"] for c in nodes
                        if c.get("revision_of") and c.get("report_task_id"))
    revisions = _unique(revisions + [e["macro_task_id"] for e in snapshot.get("report_events", [])
                                    if e.get("replaced_earlier_report") and e.get("macro_task_id")])
    return {
        "completed_work": [
            {"task": tid, "outputs": _fields(task), "sources": task.get("source_ids", [])}
            for tid, task in tasks.items() if tid in completed
        ],
        "observable_issues": issues,
        "shared_provenance": provenance,
        "revised_reports": [{"task": tid, "dependent_goals": _descendants(tid, tasks)} for tid in revisions],
    }


def remaining_work(scene, state):
    tasks = _task_map(scene)
    actionable = {g["task_id"]: g for g in state.get("actionable", [])}
    blocked = set(state.get("blocked_task_ids", [])) | set(state.get("public_conflict_blocked_task_ids", []))
    complete = set(state.get("completed_task_ids", [])) - set(actionable) - blocked
    goals = []
    for tid, task in tasks.items():
        if tid in complete:
            continue
        active = actionable.get(tid)
        parents = task.get("depends_on", [])
        unmet = [p for p in parents if p not in complete]
        goal = {
            "task": tid, "status": ("ready" if active else "blocked" if tid in blocked or unmet else "pending"),
            "goal": _semantic_goal(task, tasks),
            "outputs": _fields(task),
            "sources": task.get("source_ids", []),
            "requires": {p: _fields(tasks.get(p, {})) for p in parents},
        }
        if unmet:
            goal["unmet_prerequisites"] = unmet
        if active:
            goal["operation"] = active.get("operation")
            if active.get("known_identifiers"):
                goal["known_identifiers"] = active["known_identifiers"]
            if active.get("required_parent_fields"):
                goal["requires"] = active["required_parent_fields"]
            if active.get("target_fields") and active["target_fields"] != goal["outputs"]:
                goal["target_fields"] = active["target_fields"]
            if active.get("tools"):
                goal["reference_tools"] = active["tools"]
        goals.append(goal)
    # Preserve capability/schema for every publicly available source, even
    # alternatives outside the reference DAG. Never include raw source rows.
    sources = (scene.get("world") or {}).get("sources", {})
    catalog = []
    for public in scene.get("public", {}).get("available_source_descriptions", []):
        sid = public["source_id"]
        source = sources.get(sid, {})
        entry = {"source": sid, "modality": public.get("modality_hint"),
                 "access": source.get("access_policy") or {"mode": public.get("access_mode", "unknown")}}
        if source.get("schema"):
            entry["fields"] = source["schema"]
        if source.get("evidence_kind"):
            entry["evidence_kind"] = source["evidence_kind"]
        if source.get("independence_note"):
            entry["independence_note"] = source["independence_note"]
        catalog.append(entry)
    return {
        "reference_can_complete": bool(state.get("can_complete")),
        "max_parallel_tasks": state.get("max_parallel_tasks"),
        "goals": goals,
        "source_capabilities": catalog,
    }
