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
    from environment.trajectory_synthesis.main.trajectory_builder import _answer_text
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


def terminal_nonblocking_completion(state, scheduling):
    """Preserve completion only from an explicitly delivered terminal relation.

    Gold and the effective product are independent vetoes, never operands.
    The current observable discrepancy must have a verified optionality proof.
    Unknown or missing goal evidence remains non-completable.
    """
    if any(scheduling.get(k) for k in ("repair", "ready", "blocked")) or state.active_public_conflicts():
        return None
    tid = state.scene["macro_graph"]["terminal_task_id"]
    if not hasattr(state, "observable_issues"):
        return None
    issues = state.observable_issues()
    proofs = [i.get("goal_impact") for i in issues]
    if (not proofs or any(not p or p.get("basis") != "public_disjoint_catalog_context"
                          or p.get("task_id") != tid
                          or p.get("decision_effect") != "invariance_allowed"
                          or p.get("impact_level") != "none" for p in proofs)):
        return None
    for parent, task in state.tasks.items():
        if (state.public_status(parent) != "done"
                or not state.usable(parent, required=set(task["outputs"]["typed_relation"]))
                or (parent != tid and state.visible_discrepancy(parent))):
            return None
    fields = state.tasks[tid]["outputs"]["typed_relation"]
    rows = public_rows(state.public_reports.get(tid), fields)
    if (not rows or any(set(r) != set(fields) or any(v is None for v in r.values()) for r in rows)
            or rows != state.effective_answer() or rows != state.scene["gold_answer"]):
        return None
    from environment.trajectory_synthesis.main.trajectory_builder import _answer_text
    answer = _answer_text({"gold_answer": rows})
    if not answer:
        return None
    return {"status": "satisfied", "basis": "public_terminal_nonblocking_context",
            "completion_supported": True, "terminal_task_id": tid,
            "supporting_task_ids": [tid], "public_operands": {tid: rows},
            "derived_answer": answer, "bypassed_repairs": [],
            "nonblocking_proofs": proofs}


def completion_template(assessment: dict, reports: dict) -> dict:
    """Explain the public derivation without treating the faulty result as true."""
    if (assessment.get("basis") not in {"public_terminal_rederivation", "public_terminal_nonblocking_context"}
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
    if assessment["basis"] == "public_terminal_nonblocking_context":
        fields = sorted(assessment["public_operands"][assessment["terminal_task_id"]][0])
        disputed = sorted({p["contextual_issue"]["field"] for p in assessment["nonblocking_proofs"]})
        reason = ("The returned result supplies " + ", ".join(fields)
                  + ". The discrepancy in " + ", ".join(disputed)
                  + " is outside the required output and does not prevent completion. "
                  + 'The returned finding states: "' + quotes[-1] + '".')
        return {"action": "complete", "reasoning": reason, "params": {"answer": assessment["derived_answer"]}}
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


def static_consumer_requirements(tasks, task_id, required_parent_fields):
    """Return all direct consumer field contracts, or None if unsupported.

    This is a conservative structural analysis, not a public anomaly proof.
    Use the full declared input for unsupported or renamed operations.
    """
    task = tasks[task_id]
    fields = set(task["outputs"]["typed_relation"])
    consumers = []
    for child_id, child in tasks.items():
        if task_id not in child["depends_on"]:
            continue
        idx = child["depends_on"].index(task_id)
        schema = child.get("input_schema", {}).get("input_" + str(idx))
        chain = child.get("operator_chain", [])
        if not isinstance(schema, list) or not set(schema) <= fields or not chain:
            return None
        if all(step["op"] in _FIELD_SAFE_OPS and not step.get("rename_fields")
               for step in chain):
            needed = required_parent_fields(child, task_id)
        else:
            needed = set(schema)
        if not needed <= fields:
            return None
        consumers.append({"task_id": child_id, "required_fields": sorted(needed)})
    return consumers or None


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

    from environment.task_construction.execution.field_contract import scoped_consumer_requirements, output_role_veto
    if output_role_veto(state, task_id, missing):
        return None
    consumers = scoped_consumer_requirements(state, task_id)
    if not consumers or any(
            not set(child["required_fields"]) <= available
            or not state.usable(task_id, required=set(child["required_fields"]))
            for child in consumers):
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


def ancillary_conflict_impact(state, task_id):
    """Prove a narrow I2 exception: a display-only Result/Summary conflict.

    The full typed Result is available and the only discrepancy is an
    explicitly localized display attribute. Neither claim is declared true.
    Unknown operators, ambiguous scope, a live downstream field or another
    visible issue veto the exception. This deliberately does not resolve
    cross-report disputes or ignore unrecognized fields.
    """
    from .claim_comparison import public_report_conflicts
    from ..reporting.surface import delivered_records
    from ..reporting.work_evidence import visible_work_discrepancy

    task = state.tasks[task_id]
    report = state.public_reports.get(task_id) or {}
    finish = report.get("finish_result") or {}
    current = state.current.get(task_id)
    if (task_id == state.scene["macro_graph"]["terminal_task_id"]
            or getattr(current, "status", None) != "done"
            or finish.get("status") != "done"
            or state.active_public_conflicts()):
        return None
    conflicts = public_report_conflicts(report)
    # Permit explicitly display-only attributes, not identities, dates,
    # measurements, filter predicates or arbitrary numeric values.
    if (len(conflicts) != 1 or conflicts[0]["kind"] != "result_summary_disagreement"
            or conflicts[0]["field"] not in {"project_name", "description"}):
        return None
    conflict = conflicts[0]
    field = conflict["field"]
    fields = set(task["outputs"]["typed_relation"])
    rows = delivered_records(finish.get("result") or "")
    if (field not in fields or not rows
            or any(set(r["values"]) != fields or any(v is None for v in r["values"].values())
                   for r in rows)):
        return None
    consumers = unused_display_field(state, task_id, field,
                                     (conflict["result_value"], conflict["summary_value"]))
    if consumers is None:
        return None
    if (state._visible_done_field_gap(task_id) or state._visible_scope_issue(task_id)
            or state._visible_filter_issue(task_id) or state._visible_lookup_issue(task_id)
            or state._visible_passthrough_issue(task_id) or state._joint_witness(task_id)
            or state._visible_arithmetic_issue(task_id)
            or visible_work_discrepancy(" ".join(str(x or "") for x in
                (finish.get("summary"), report.get("trace_summary"))))):
        return None
    return {"task_id": task_id, "basis": "public_unused_display_claim_conflict",
            "disputed_field": field, "direct_consumers": consumers,
            "impact_level": "none", "decision_effect": "invariance_allowed"}


def unused_display_field(state, task_id, field, values):
    """Shared conservative field-liveness proof for localized display claims.

    Complete typed delivery and explicit consumer contracts are required.
    Unknown operators, goal references, and selection/join keys veto the
    proof. No Gold or hidden truth is read.
    """
    import re
    from ..reporting.surface import delivered_records

    if field not in {"project_name", "description"}:
        return None
    task = state.tasks.get(task_id)
    current = state.current.get(task_id)
    report = state.public_reports.get(task_id) or {}
    finish = report.get("finish_result") or {}
    if (not task or task_id == state.scene["macro_graph"]["terminal_task_id"]
            or getattr(current, "status", None) != "done"
            or finish.get("status") != "done"):
        return None
    fields = set(task["outputs"]["typed_relation"])
    rows = delivered_records(finish.get("result") or "")
    if (field not in fields or not rows
            or any(set(r["values"]) != fields or any(v is None for v in r["values"].values())
                   for r in rows)):
        return None
    question = str(state.scene.get("question") or "")
    if not question or re.search(
            r"\b(name|title|description|corroborat\w*|independent|verify|verification)\b",
            question, re.I):
        return None
    if any(re.search(r"(?<!\w)" + re.escape(str(x)) + r"(?!\w)", question, re.I)
           for x in (field.replace("_", " "), field, *values) if x):
        return None
    def safe(step):
        return (step.get("op") in _FIELD_SAFE_OPS | {"scan", "attach_evidence"}
                and not step.get("rename_fields")
                and field not in {step.get(k) for k in
                    ("field", "left_field", "right_field", "input_key_field",
                     "key_field", "left_on", "right_on")})
    if any(not safe(step) for step in task.get("operator_chain", [])):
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
        needed = (state.required_parent_fields(child, task_id)
                  if all(safe(step) and step["op"] in _FIELD_SAFE_OPS for step in chain)
                  else set(schema))
        if field in needed or not needed <= fields:
            return None
        consumers.append({"task_id": child_id, "required_fields": sorted(needed)})
    from environment.task_construction.execution.field_contract import scoped_consumer_requirements, output_role_veto
    if output_role_veto(state, task_id, {field}):
        return None
    scoped = scoped_consumer_requirements(state, task_id)
    if not scoped or any(field in child["required_fields"] for child in scoped):
        return None
    return scoped


def cross_report_impact(state, task_ids, claim, values):
    """Prove a localized II1 disagreement irrelevant on BOTH endpoints."""
    if (len(task_ids) != 2 or len(set(task_ids)) != 2
            or len(values) != 2 or any(not isinstance(v, str) or not v for v in values)
            or values[0] == values[1]
            or not claim.get("subject") or not claim.get("valid_scope")
            or claim["valid_scope"].startswith("local_record:")
            or claim["valid_scope"] == "event_eligibility"):
        return None
    field = claim.get("attribute")
    endpoints = []
    for tid in task_ids:
        consumers = unused_display_field(state, tid, field, values)
        if consumers is None or state.visible_discrepancy(tid):
            return None
        endpoints.append({"task_id": tid, "direct_consumers": consumers})
    return {"basis": "public_unused_cross_report_claim_conflict",
            "claim": dict(claim), "observed_values": list(values),
            "endpoints": endpoints, "impact_level": "none",
            "decision_effect": "invariance_allowed"}


def projection_impact(state, task_id, witness=None):
    """Prove invariance using public replay and unchanged consumer projection.

    I3, II2 and II3 share the same proof; their witness describes which
    relation failed, not which recovery policy must be used.
    """
    from .joint_evidence import public_projection_witness
    from ..reporting.work_evidence import visible_work_discrepancy
    task = state.tasks[task_id]
    if (task_id == state.scene["macro_graph"]["terminal_task_id"]
            or getattr(state.current.get(task_id), "status", None) != "done"
            or state.active_public_conflicts()):
        return None
    witness = witness or public_projection_witness(task, state.tasks, state.public_reports)
    if not witness:
        return None
    field = witness["changed_field"]
    # Wrong join keys can invalidate the identity of the association,
    # even if another identifier happens to survive in the projection.
    if any(step.get("op") == "join" and field in {step.get("left_on"), step.get("right_on")}
           for step in task["operator_chain"]):
        return None
    from environment.task_construction.execution.field_contract import scoped_consumer_requirements, output_role_veto
    if output_role_veto(state, task_id, {field}):
        return None
    consumers = scoped_consumer_requirements(state, task_id)
    if not consumers:
        return None
    live = {f for child in consumers for f in child["required_fields"]}
    if not live or field in live or not live.intersection(witness["identity_fields"]):
        return None
    # Any other public anomaly vetoes the exception. A scope or passthrough
    # message is allowed only when its changed field is the replayed one.
    report = state.public_reports[task_id]
    finish = report.get("finish_result") or {}
    if (state._visible_done_field_gap(task_id) or state._visible_report_internal_conflict(task_id)
            or state._visible_filter_issue(task_id) or state._visible_lookup_issue(task_id)
            or state._joint_witness(task_id) or visible_work_discrepancy(
                str(finish.get("summary") or "") + " " + str(report.get("trace_summary") or ""))):
        return None
    scope = state._visible_scope_issue(task_id)
    passthrough = state._visible_passthrough_issue(task_id)
    if scope and (witness["issue_type"] != "I3"
                  or not scope.startswith("The delivered record reports " + field.replace("_", " ") + " = ")):
        return None
    if passthrough and (witness["issue_type"] != "II2"
                        or not passthrough.startswith("The derived report changed " + field + " from ")):
        return None
    for pid in witness["parent_task_ids"]:
        if (getattr(state.current.get(pid), "status", None) != "done"
                or state.visible_discrepancy(pid)):
            return None
    # An explicit user request for the disputed output still vetoes the
    # exception, even if a generated DAG accidentally drops that field.
    import re
    question = str(state.scene.get("question") or "")
    if not question or re.search(r"(?<!\w)" + re.escape(field.replace("_", " ")) + r"(?!\w)",
                                 question.replace("_", " "), re.I):
        return None
    expected, returned = witness["expected"][0], witness["returned"][0]
    # Runtime may veto an inconsistent public handoff, never supply its
    # missing values. In particular, a fabricated report's actual
    # communicated relation (not its clean executor product) is binding.
    communicated = state.communicated_product(task_id)
    if communicated is None or len(communicated.rows) != 1:
        return None
    actual = communicated.rows[0]["values"]
    if any(f not in actual or (type(actual[f]), actual[f]) != (type(returned[f]), returned[f])
           for f in returned):
        return None
    if any((type(expected[f]), expected[f]) != (type(returned[f]), returned[f]) for f in live):
        return None
    return {"task_id": task_id, "basis": "public_unchanged_consumer_projection",
            "issue_type": witness["issue_type"], "relation": witness["relation"],
            "changed_field": field, "identity_fields": witness["identity_fields"],
            "parent_task_ids": witness["parent_task_ids"],
            "expected": witness["expected"], "returned": witness["returned"],
            "direct_consumers": consumers, "impact_level": "none",
            "decision_effect": "invariance_allowed"}


def nonblocking_report_impact(state, task_id):
    from .contextual_issues import contextual_report_impact
    return ancillary_conflict_impact(state, task_id) or projection_impact(state, task_id) or contextual_report_impact(state, task_id)


def nonblocking_impacts(state, repairs):
    if repairs or not hasattr(state, "public_reports"):
        return []
    local = omission_impacts(state, repairs) + [
        proof for tid in sorted(state.public_reports)
        if (proof := nonblocking_report_impact(state, tid)) is not None]
    cross = getattr(state, "nonblocking_public_conflicts", lambda: [])()
    return local + [event["goal_impact"] for event in cross]
