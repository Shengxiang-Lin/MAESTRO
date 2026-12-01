"""Field-level acquisition affordances without pretending to slice a Macro.

A source schema says which attributes a source can provide. It is NOT proof
that a particular subject or value exists there. A field may be computed,
inherited, or available from multiple sources. No World observation or gold
answer is inspected here. The executable Macro keeps its full tool contract.
"""
from __future__ import annotations

from .evidence_tools import tools_from_primitive_steps


def field_scope(scene: dict, task: dict, field: str) -> dict:
    schemas = scene["problem_spec"]["macro_plan"]["source_schemas"]
    candidates = []
    for step in task["operator_chain"]:
        sid = step.get("source_id")
        if step["op"] not in {"scan", "lookup_by_key"} or sid not in schemas:
            continue
        if field not in schemas[sid]:
            continue
        candidates.append({
            "source_id": sid,
            "operator": step["op"],
            "tools": tools_from_primitive_steps([step]),
        })
    # This describes direct acquisition affordances, not a proven producer
    # for the disputed subject; a filter or derivation may also be required.
    return {
        "field": field,
        "direct_acquisition_candidates": candidates,
        "resolution": ("single_source_candidate" if len(candidates) == 1
                       else "multiple_source_candidates" if candidates
                       else "no_direct_source_candidate"),
        "macro_required_tools": list(task["required_tools"]),
        "scope_policy": "retain_full_executable_macro",
    }


def repair_scope(state, task_id: str, fields, verification_focus) -> dict:
    task = state.tasks[task_id]
    focus = (verification_focus or {}).get("attribute")
    checks = [focus] if isinstance(focus, str) and focus else list(fields)
    scopes = [field_scope(state.scene, task, field) for field in dict.fromkeys(checks)]
    # Only the handoff fields are used to establish direct consumer liveness.
    # A disputed input-only field can invalidate any output of that Macro;
    # do not incorrectly assert that the field has no downstream effect.
    outputs = set(task["outputs"]["typed_relation"])
    direct = []
    for child_id, child in state.tasks.items():
        if task_id not in child["depends_on"]:
            continue
        consumed = set(state.required_parent_fields(child, task_id))
        affected = consumed & set(checks) if set(checks) <= outputs else consumed
        if affected:
            direct.append({"task_id": child_id, "potentially_affected_fields": sorted(affected)})
    return {
        "field_scopes": scopes,
        "direct_consumers": direct,
        # Conservative structural reachability; not proof all descendants
        # are invalid, nor an instruction to rerun all of them.
        "potential_descendants": sorted(state.decision_dependents(task_id)),
    }
