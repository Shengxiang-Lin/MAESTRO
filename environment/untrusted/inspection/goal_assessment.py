"""Conservative goal sufficiency from delivered evidence, not task status.

The first supported alternative is a bounded Main-local terminal derivation.
A faulty terminal WorkProduct remains faulty in the execution ledger. Public
operands and the *issued* task instruction must independently establish the
answer. Unsupported relations retain the ordinary recovery policy.
"""
from __future__ import annotations

from .joint_evidence import joint_expected, joint_result_rows, public_rows

_LOCAL_RELATIONS = {
    "absolute_difference", "ratio", "percentage", "compare_select",
    "temporal_difference", "temporal_midpoint",
}
_LOCAL_OPS = {
    "join", "project", "unique", "goal_format", "goal_compute",
    "derive_arithmetic", "derive_comparison", "derive_percentage",
    "derive_date_gap",
}


def terminal_derivation(state, scheduling: dict, *, allow_missing=False) -> dict | None:
    """Return an independent public proof for bypassing a faulty terminal.

    This is deliberately narrower than general goal sufficiency: only a
    source-free, previously assigned terminal calculation is supported.
    No future execution, source access or hidden values are used. All other
    necessary tasks must already be usable, with no unresolved cross-report
    disagreement. A hidden private correctness check may reject a candidate
    but can never supply its answer or operands.
    """
    tid = state.scene["macro_graph"]["terminal_task_id"]
    task = state.tasks[tid]
    status = state.public_status(tid)
    # A missing retry may still leave sufficient, already delivered operands.
    # Opt in only for executed continuations; the original fork policy is unchanged.
    missing = (allow_missing and status == "missing"
               and tid in state.public_reports
               and state.public_reports[tid].get("finish_result") is None)
    if (tid not in scheduling["repair"] or tid not in state.public_reports
            or (not missing and (status != "done" or not state.visible_discrepancy(tid)))
            or task.get("source_ids") or not task.get("depends_on")):
        return None
    # Fail closed on additional gaps; field-level irrelevance and alternative
    # acquisition routes require an explicit goal contract, not a guess.
    if (set(scheduling["repair"]) - {tid} or scheduling["ready"]
            or set(scheduling["blocked"]) - {tid}
            or state.active_public_conflicts()):
        return None
    chain = task.get("operator_chain", [])
    if not chain or any(step["op"] not in _LOCAL_OPS for step in chain):
        return None
    for parent in state.tasks:
        if parent == tid:
            continue
        if (state.public_status(parent) != "done"
                or not state.usable(parent, required=set(
                    state.tasks[parent]["outputs"]["typed_relation"]))
                or state.visible_discrepancy(parent)):
            return None
    proof = joint_expected(task, state.tasks, state.public_reports)
    if (not proof or proof.get("cardinality")
            or not set(proof["relation"].split("+")) <= _LOCAL_RELATIONS
            or len(proof["expected"]) != 1
            or set(proof["operands"]) != set(task["depends_on"])):
        return None
    # Do not infer an inconsistent output from a generic repair flag.
    # The wrong terminal answer must itself be observable and parseable.
    report = state.public_reports[tid]
    fields = task["outputs"]["typed_relation"]
    if not missing:
        returned = (joint_result_rows(report, fields, proof.get("structured"))
                    or public_rows(report, fields))
        if not returned or returned == proof["expected"]:
            return None
    # The proof is a public calculation; Gold is only a fail-closed validator.
    if proof["expected"] != state.scene["gold_answer"]:
        return None
    from environment.trusted.main.trajectory_builder import _answer_text
    answer = _answer_text({"gold_answer": proof["expected"]})
    if not answer or answer != _answer_text(state.scene):
        return None
    return {
        "status": "satisfied",
        "basis": "public_terminal_rederivation",
        **({"missing_terminal_delivery": True} if missing else {}),
        "completion_supported": True,
        "terminal_task_id": tid,
        "supporting_task_ids": list(task["depends_on"]),
        "relation": proof["relation"],
        "public_operands": proof["operands"],
        "derived_answer": answer,
        "bypassed_repairs": [tid],
    }


def completion_template(assessment: dict, reports: dict) -> dict:
    """Explain the public derivation without treating the faulty result as true."""
    if (assessment.get("basis") != "public_terminal_rederivation"
            or not assessment.get("completion_supported")):
        raise ValueError("completion_requires_public_goal_proof")
    quotes = []
    for tid in assessment["supporting_task_ids"]:
        result = reports[tid]["finish_result"]["result"]
        quote = result.strip().replace("\n", " ")[:360].rstrip()
        if quote:
            quotes.append(quote)
    if not quotes:
        raise ValueError("completion_requires_visible_operands")
    reason = (
        ("The delegated final calculation did not return a result. "
         if assessment.get("missing_terminal_delivery") else
         "The reported final calculation is inconsistent with the earlier findings. ")
        + "The requested " + assessment["relation"].replace("_", " ").replace("+", " and ")
        + " can be recomputed using the already returned evidence, without another lookup. "
        + 'The returned finding states: "' + quotes[-1] + '".'
    )
    return {"action": "complete", "reasoning": reason,
            "params": {"answer": assessment["derived_answer"]}}


# Only operators whose field dependency analysis is conservative here.
# Unknown operators, renamed projections, and deduplication may depend on
# values not carried to the output; use the full input schema in those cases.
_FIELD_SAFE_OPS = {"project", "take", "sort", "filter_eq", "filter_gte",
                   "lookup_by_key", "join"}


def field_omission_impact(state, task_id: str) -> dict | None:
    """Prove a narrow non-goal-relevant omission from public deliveries.

    This is not a general irrelevance oracle. Both the complete-row
    statement and the explicit missing field must be visible. The static
    consumer contract may conservatively veto irrelevance. Runtime data
    may reject an inconsistent witness, never supply a missing observation.
    All direct consumers (including already executed ones) are checked,
    so an optional output cannot hide a live dependency or sort/filter key.
    """
    from ..reporting.surface import COMPLETE_ROW_PARTIAL_FIELDS, delivered_records
    from .claim_comparison import public_report_conflicts

    task = state.tasks[task_id]
    if task_id == state.scene["macro_graph"]["terminal_task_id"]:
        return None
    current = state.current.get(task_id)
    report = state.public_reports.get(task_id) or {}
    finish = report.get("finish_result") or {}
    if (getattr(current, "status", None) != "partial"
            or current.runtime.get("rows_complete") is not True
            or current.runtime.get("delivery_fault_kind") != "field_not_delivered"
            or finish.get("status") not in {"partial", "done"}
            or COMPLETE_ROW_PARTIAL_FIELDS not in (finish.get("summary") or "")):
        return None
    rows = delivered_records(finish.get("result") or "")
    fields = set(task["outputs"]["typed_relation"])
    if not rows or any(set(row["values"]) != fields for row in rows):
        return None
    missing = {f for f in fields if all(row["values"][f] is None for row in rows)}
    available = fields - missing
    if (not missing or not available
            or any(row["values"][f] is None for row in rows for f in available)
            or missing != set(current.runtime.get("missing_fields", []))
            or not available <= set(current.available_fields)):
        return None
    from ..runtime.faults import relation_rows
    if [row["values"] for row in rows] != [row["values"] for row in relation_rows(current.product)]:
        return None
    if public_report_conflicts(report) or state.active_public_conflicts():
        return None
    # Partial status must not conceal a separate publicly visible error.
    from ..reporting.work_evidence import visible_work_discrepancy
    if (visible_work_discrepancy(" ".join(str(x or "") for x in (
            finish.get("summary"), report.get("trace_summary"))))
            or state._visible_scope_issue(task_id)
            or state._visible_filter_issue(task_id)
            or state._visible_lookup_issue(task_id)
            or state._visible_passthrough_issue(task_id)
            or state._joint_witness(task_id)):
        return None

    consumers = []
    for child_id, child in state.tasks.items():
        if task_id not in child["depends_on"]:
            continue
        idx = child["depends_on"].index(task_id)
        schema = child.get("input_schema", {}).get("input_" + str(idx))
        chain = child.get("operator_chain", [])
        if not isinstance(schema, list) or not set(schema) <= fields or not chain:
            return None
        if all(step["op"] in _FIELD_SAFE_OPS
               and not step.get("rename_fields") for step in chain):
            needed = state.required_parent_fields(child, task_id)
        else:
            needed = set(schema)
        if not needed <= available or not state.usable(task_id, required=needed):
            return None
        consumers.append({"task_id": child_id, "required_fields": sorted(needed)})
    if not consumers:
        return None
    return {
        "task_id": task_id,
        "basis": "public_complete_rows_unused_fields",
        "missing_fields": sorted(missing),
        "available_fields": sorted(available),
        "direct_consumers": consumers,
        "impact_level": "none",
        "decision_effect": "invariance_allowed",
    }


def omission_impacts(state, repairs) -> list[dict]:
    """Private verified impact labels; do not alter the execution ledger."""
    if not hasattr(state, "public_reports") or repairs:
        return []
    return [proof for tid in sorted(state.public_reports)
            if (proof := field_omission_impact(state, tid)) is not None]
