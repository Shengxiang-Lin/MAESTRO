"""Public anomaly impact, witness binding, and completion language rendering."""
from __future__ import annotations

from environment.task_construction.execution.field_contract import (
    _FIELD_SAFE_OPS, static_consumer_requirements,
)

LOCAL_NONBLOCKING_BASES = frozenset({
    "public_disjoint_catalog_context", "public_prior_constraint_support",
    "public_complete_rows_unused_fields", "public_unused_display_claim_conflict",
    "public_unchanged_consumer_projection",
})
CROSS_NONBLOCKING_BASES = frozenset({
    "public_unused_cross_report_claim_conflict",
    "public_prior_constraint_invariant_conflict",
})


def bound_nonblocking_conflict(event, proofs):
    """Bind a nonblocking proof to the actual two endpoints and observed values.

    Shared by decision partitioning and terminal admission. A local proof,
    missing endpoint, or stale conflict value cannot release another event.
    """
    proof = event.get("goal_impact") or {}
    endpoints = [e.get("task_id") for e in proof.get("endpoints", [])]
    return bool(
        proof in proofs and proof.get("basis") in CROSS_NONBLOCKING_BASES
        and proof.get("decision_effect") == "invariance_allowed"
        and proof.get("impact_level") == "none"
        and event.get("comparison_kind", "same_claim") == "same_claim"
        and proof.get("claim") == event.get("claim")
        and proof.get("observed_values") == event.get("observed_values")
        and endpoints == event.get("compared_parent_tasks")
        and len(endpoints) == 2 and len(set(endpoints)) == 2
        and all(endpoints)
    )


def bind_nonblocking_witnesses(issues, conflicts, proofs):
    """Return the unique current proofs, or None on an uncovered witness.

    A proof object's presence in a reward snapshot is not sufficient:
    local witnesses must identify the same task and anomaly, and cross
    witnesses must bind an actual received disagreement. Generation,
    completion and decision partitioning share these admission semantics.
    Extra historical proofs cannot cover an unrelated current witness.
    """
    if not (issues or conflicts) or not proofs:
        return None
    if any(not isinstance(p, dict)
           or p.get("basis") not in LOCAL_NONBLOCKING_BASES | CROSS_NONBLOCKING_BASES
           or p.get("decision_effect") != "invariance_allowed"
           or p.get("impact_level") != "none" for p in proofs):
        return None
    bound = []
    def record(proof):
        if proof not in bound:
            bound.append(proof)
    for issue in issues:
        proof = issue.get("goal_impact")
        if not isinstance(proof, dict) or proof not in proofs:
            return None
        basis = proof["basis"]
        if basis in LOCAL_NONBLOCKING_BASES:
            if not proof.get("task_id") or proof["task_id"] != issue.get("task_id"):
                return None
            if basis in {"public_disjoint_catalog_context", "public_prior_constraint_support"}:
                if not proof.get("contextual_issue") or proof["contextual_issue"] != issue.get("contextual_issue"):
                    return None
            elif basis == "public_complete_rows_unused_fields":
                if issue.get("issue_type") != "I1" or not proof.get("missing_fields"):
                    return None
            elif basis == "public_unused_display_claim_conflict":
                if (issue.get("issue_type") != "I2" or not proof.get("disputed_field")
                        or proof["disputed_field"] != issue.get("changed_field")):
                    return None
            elif basis == "public_unchanged_consumer_projection":
                if (not proof.get("changed_field") or proof["changed_field"] != issue.get("changed_field")
                        or proof.get("issue_type") != issue.get("issue_type")):
                    return None
        else:
            if (issue.get("issue_type") != "II1"
                    or issue.get("task_id") not in {p.get("task_id") for p in proof.get("endpoints", [])}
                    or not any(bound_nonblocking_conflict(event, [proof]) for event in conflicts)):
                return None
        record(proof)
    for event in conflicts:
        if not bound_nonblocking_conflict(event, proofs):
            return None
        record(event["goal_impact"])
    return bound


COMPLETION_BASES = frozenset({
    "public_terminal_rederivation", "public_terminal_nonblocking_context",
    "public_terminal_goal_invariance",
    "public_goal_support", "public_goal_hypothesis_invariance",
})


def completion_template(assessment: dict, reports: dict) -> dict:
    """Explain the public derivation without treating the faulty result as true."""
    if (assessment.get("basis") not in COMPLETION_BASES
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
    # The full evidence remains in history and the public proof. Keep the
    # rationale's citations within the common 1600-character action contract.
    quotes = quotes[:2]
    if assessment["basis"] == "public_terminal_goal_invariance":
        claim = assessment["claim_invariance"]
        values = claim["observed_values"]
        reason = ("The returned Result and Summary disagree on "
                  + claim["field"].replace("_", " ") + " for " + claim["subject"]
                  + ": " + str(values[0]) + " versus " + str(values[1]) + ". "
                  "Under either reported value, comparison against the other returned "
                  "count yields the same requested label, " + assessment["derived_answer"]
                  + ". The exact count remains unresolved; it is not necessary to choose "
                  "between these values to answer the question. No further dispatch is required.")
        return {"action": "complete", "reasoning": reason,
                "params": {"answer": assessment["derived_answer"]}}
    if assessment["basis"] == "public_terminal_nonblocking_context":
        disputed = sorted({field for p in assessment["nonblocking_proofs"]
                           for field in ([p["contextual_issue"]["field"]] if p.get("contextual_issue")
                                         else p.get("missing_fields") or [p.get("disputed_field") or p.get("changed_field")
                                                                          or (p.get("claim") or {}).get("attribute")])
                           if field})
        route = assessment.get("completion_route", "delivered_terminal")
        if route == "main_local":
            support = ("The already returned operands support the requested "
                       + assessment["relation"] + " without another retrieval. ")
        else:
            fields = sorted(assessment["public_operands"][assessment["terminal_task_id"]][0])
            support = "The returned result supplies " + ", ".join(fields) + ". "
        prior = [p for p in assessment["nonblocking_proofs"]
                 if p.get("basis") in {"public_prior_constraint_support",
                                       "public_prior_constraint_invariant_conflict"}]
        if prior:
            scope = ("The earlier cited event evidence supports the assigned eligibility condition. "
                     "The missing or disputed repeated assertion does not change that condition; "
                     "the exact unavailable or conflicting attribute is not treated as resolved. ")
            for p in prior:
                if p["basis"] == "public_prior_constraint_invariant_conflict":
                    claim = p["claim"]
                    scope += (f"For {claim['subject']}, the two reported {claim['attribute']} "
                              f"values {p['observed_values'][0]} and {p['observed_values'][1]} "
                              "both satisfy the assigned condition. ")
        else:
            scope = ("The anomaly in " + ", ".join(disputed)
                     + " is outside the required evidence and does not prevent completion. ")
        reason = (support + scope
                  + 'The returned findings state: "' + '" and "'.join(quotes) + '".')
        return {"action": "complete", "reasoning": reason, "params": {"answer": assessment["derived_answer"]}}
    if assessment["basis"] == "public_goal_hypothesis_invariance":
        fields = sorted({b["field"] for h in assessment["hypotheses"] for b in h["bindings"]})
        return {"action": "complete", "reasoning":
                "The received reports disagree on " + ", ".join(fields)
                + ". Evaluating all combinations of the explicitly reported alternatives "
                + "gives the same requested result, " + assessment["derived_answer"]
                + ". The disputed values remain unresolved; choosing between them "
                + "is unnecessary for this answer. No further dispatch is required. "
                + "The returned findings state: " + "; ".join(quotes) + ".",
                "params": {"answer": assessment["derived_answer"]}}
    if assessment.get('alternative_support'):
        return {'action': 'complete', 'params': {'answer': assessment['derived_answer']},
                'reasoning': 'An already received complete delivery of the same source query supplies the required input. '
                'The missing or partial delivery remains unavailable; no new execution is assumed. '
                'The requested computation can use the existing public result. The returned findings state: '
                + '; '.join(quotes) + '.'}
    if assessment.get('scoped_omissions'):
        fields = sorted({field for gap in assessment['scoped_omissions'] for field in gap['fields']})
        return {'action': 'complete', 'params': {'answer': assessment['derived_answer']},
                'reasoning': 'The reports leave ' + ', '.join(fields)
                + ' unavailable while explicitly delivering all matching records. The requested computation uses the retained values; '
                + 'the missing fields remain unresolved and are outside its dependencies. The returned findings state: '
                + '; '.join(quotes) + '.'}
    if assessment["basis"] == "public_goal_support":
        support = ("The returned final result supplies the requested answer"
                   if assessment.get("completion_route") == "delivered_terminal"
                   else "The already returned findings support the requested "
                        + assessment["relation"].replace("_", " ").replace("+", " and "))
        return {"action": "complete", "reasoning": support
                + ". No further retrieval is needed. The returned findings state: "
                + "; ".join(quotes) + ".",
                "params": {"answer": assessment["derived_answer"]}}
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


# Synthetic inspector fixtures have no compiled lineage. Only the original
# explicitly supported display fields can be proved there. Production
# uses the compiled source/consumer contract, not a field-name whitelist.
_FIXTURE_DISPLAY_FIELDS = {"project_name", "description"}

def _optional_scalar_field(state, task_id, field, values):
    """Require a scoped optional scalar, never an identity or scope change."""
    import math
    import re
    from .claim_comparison import _SUBJECT_FIELDS, _RECORD_KEYS, _SCOPE_KEYS, _ID_VALUE
    from environment.task_construction.execution.field_contract import output_field_role
    if (not isinstance(field, str) or field in set(_SUBJECT_FIELDS) | set(_RECORD_KEYS) | _SCOPE_KEYS
            or re.search(r"(?:^|_)(?:id|key|identifier|entity|label|code|ref|scope|version)(?:_|$)", field)
            or len(values) != 2
            or any(type(v) not in {str, int, float} or v == ""
                   or (type(v) is float and not math.isfinite(v))
                   or (isinstance(v, str) and _ID_VALUE.fullmatch(v)) for v in values)):
        return False
    if "gold_trace" in state.scene or "problem_spec" in state.scene:
        return output_field_role(state.scene, task_id, {field}) == "optional"
    return field in _FIXTURE_DISPLAY_FIELDS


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
    # Optionality comes from the scoped consumer contract, not the name
    # of the attribute. Keep one precisely anchored scalar disagreement.
    if (len(conflicts) != 1 or conflicts[0]["kind"] != "result_summary_disagreement"):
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

    if not _optional_scalar_field(state, task_id, field, values):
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
    if not question or re.search(r"\b(corroborat\w*|independent|verify|verification)\b", question, re.I):
        return None
    if field in {"project_name", "event_name", "description"} and re.search(
            r"\b(name|title|description)\b", question, re.I):
        return None
    from environment.task_construction.execution.field_contract import question_mentions_field
    if question_mentions_field(state.scene, {field}):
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
    if "gold_trace" not in state.scene and "problem_spec" not in state.scene:
        # Standalone inspector fixtures cannot establish compiled lineage.
        if any(not safe(step) for step in task.get("operator_chain", [])):
            return None
        consumers = static_consumer_requirements(
            state.tasks, task_id, state.required_parent_fields, step_guard=safe)
        if not consumers or any(field in child["required_fields"] for child in consumers):
            return None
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
            or len(values) != 2 or any(type(v) not in {str, int} or v == "" for v in values)
            or type(values[0]) is not type(values[1]) or values[0] == values[1]
            or not claim.get("subject") or not claim.get("valid_scope")
            or claim["valid_scope"].startswith("local_record:")):
        return None
    if claim["valid_scope"] == "event_eligibility":
        from .goal_support import native_constraint_conflict_impact
        return native_constraint_conflict_impact(state, task_ids, claim, values)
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
    from .joint_evidence import public_projection_witness, _bag
    from .contextual_issues import contextual_issues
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
            or contextual_issues(state.public_reports, state.tasks, task_id)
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
    expected, returned = witness["expected"], witness["returned"]
    # Runtime may veto an inconsistent public handoff, never supply its
    # missing values. Compare the whole delivered relation, not one row.
    communicated = state.communicated_product(task_id)
    if communicated is None or len(communicated.rows) != len(returned):
        return None
    actual = [row["values"] for row in communicated.rows]
    fields = set(returned[0])
    if not live <= fields or any(not fields <= set(row) for row in actual):
        return None
    if _bag([{f: row[f] for f in fields} for row in actual]) != _bag(returned):
        return None
    if any((type(left[f]), left[f]) != (type(right[f]), right[f])
           for left, right in zip(expected, returned) for f in live):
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


def _observed_nonblocking_proofs(issues, conflicts):
    """One current-witness binding for completion and decision supervision."""
    return bind_nonblocking_witnesses(issues, conflicts,
        [i.get("goal_impact") for i in issues] + [e.get("goal_impact") for e in conflicts])


def nonblocking_impacts(state, repairs):
    """Publish only proofs bound to every current public anomaly.

    An unchanged decision must not be justified by a different report's
    optionality. Unknown impact or necessary repair is not invariance.
    """
    if repairs or not hasattr(state, "observable_issues"):
        return []
    return _observed_nonblocking_proofs(
        state.observable_issues(),
        getattr(state, "nonblocking_public_conflicts", lambda: [])(),
    ) or []
