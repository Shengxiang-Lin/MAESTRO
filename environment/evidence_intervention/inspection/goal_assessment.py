"""Conservative goal sufficiency from delivered evidence, not task status.

The first supported alternative is a bounded Main-local terminal derivation.
A faulty terminal WorkProduct remains faulty in the execution ledger. Public
operands and the *issued* task instruction must independently establish the
answer. Unsupported relations retain the ordinary recovery policy.
"""
from __future__ import annotations

from environment.task_construction.execution.field_contract import (
    _FIELD_SAFE_OPS, static_consumer_requirements,
)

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
    current_goal = bool(state.scene.get("problem_spec", {}).get("macro_plan", {}).get("goal_spec"))
    # Current Goal Plans may finish after a missing delegated calculation
    # when the same simple public replay independently proves sufficiency.
    # The existing continuation opt-in remains unchanged for older contracts.
    missing = ((allow_missing or current_goal) and status == "missing"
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
    report = state.public_reports[tid]
    fields = task["outputs"]["typed_relation"]
    if current_goal:
        from .public_goal import replay_public_goal, public_comparison_witness, compare_verify_contract
        from .joint_evidence import _relation_spec, joint_witness
        # Verify the actual public operation/assignment separately from the
        # frozen admission contract. A generic repair flag is not a witness.
        public = replay_public_goal(state.scene, state.public_reports)
        if not public.get("completion_supported"):
            return None
        if missing:
            if not public.get("main_local_recommended"):
                return None
            relation = _relation_spec(task, report, tasks=state.tasks, reports=state.public_reports)
            if relation is None and compare_verify_contract(state.scene, task, report):
                relation = "compare_select"
            if relation is None:
                return None
        else:
            witness = (joint_witness(task, state.tasks, state.public_reports)
                       or public_comparison_witness(state.scene, tid, state.public_reports))
            if (not witness or witness.get("cardinality")
                    or witness.get("expected") != public["expected"]
                    or witness.get("returned") == public["expected"]):
                return None
            relation = witness["relation"]
        if not set(relation.split("+")) <= _LOCAL_RELATIONS:
            return None
        proof = {"expected":public["expected"], "operands":public["public_operands"],
                 "relation":relation}
    else:
        proof = joint_expected(task, state.tasks, state.public_reports)
        if (not proof or proof.get("cardinality")
                or not set(proof["relation"].split("+")) <= _LOCAL_RELATIONS
                or len(proof["expected"]) != 1
                or set(proof["operands"]) != set(task["depends_on"])):
            return None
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
        **({"resolution_engine": "public_goal_replay"} if current_goal else {}),
        **({"missing_terminal_delivery": True} if missing else {}),
        "completion_supported": True,
        "terminal_task_id": tid,
        "supporting_task_ids": list(task["depends_on"]),
        "relation": proof["relation"],
        "public_operands": proof["operands"],
        "derived_answer": answer,
        "bypassed_repairs": [tid],
    }


def _local_final_operands(state, tid):
    """Replay only the existing source-free Main-local comparison/percentage.

    The question must explicitly request that calculation; the frozen
    graph supplies a contract, not missing facts. No synthetic terminal
    report, hidden product, or gold value is used as an operand.
    """
    import re
    from environment.trajectory_synthesis.main.trajectory_builder import _main_local_terminal
    from environment.task_construction.execution.program_ir import Relation, _apply, ProgramError
    scene, task = state.scene, state.tasks[tid]
    plan = scene.get("problem_spec", {}).get("macro_plan", {})
    if plan.get("goal_spec"):
        from .public_goal import replay_public_goal
        proof = replay_public_goal(scene, state.public_reports)
        if proof.get("completion_supported") and proof.get("main_local_recommended"):
            return proof["expected"], proof["public_operands"], proof["relation"]
        return None
    if not _main_local_terminal(scene["macro_graph"]):
        return None
    kind = plan.get("goal_resolution", {}).get("kind")
    question = scene.get("question", "").casefold()
    expected_fields = {
        "comparison": ("metric_a", "metric_b", "higher_count_source", "derive_comparison"),
        "calculation": ("completed_count", "total_count", "completion_rate_percent", "derive_percentage"),
    }.get(kind)
    if not expected_fields:
        return None
    left, right, output_field, operation = expected_fields
    if kind == "comparison":
        if not (re.search(r"\b(higher|greater|larger)\b", question)
                and re.search(r"\b(count|number|total)s?\b", question)
                and re.search(r"\b(first|1st)\b", question)
                and re.search(r"\b(second|2nd)\b", question)):
            return None
    elif not (re.search(r"\b(completion rate|percent(?:age)?)\b", question)
              and re.search(r"\b(round(?:ed|ing)? down|floor(?:ed|ing)?|truncat(?:e|ed|ing|ion))\b", question)
              and re.search(r"\b(whole|integer|whole-number)\s+(?:number\s+)?percent(?:age)?\b", question)):
        return None
    chain = task["operator_chain"]
    derive = [s for s in chain if s["op"] in {"derive_comparison", "derive_percentage"}]
    if (len(derive) != 1 or derive[0]["op"] != operation
            or (derive[0].get("left_field"), derive[0].get("right_field"), derive[0].get("output_field"))
            != (left, right, output_field)
            or task["outputs"]["typed_relation"] != [output_field]
            or plan.get("goal", {}).get("answer_field") != output_field):
        return None
    parents = task["depends_on"]
    external = task.get("external_inputs", [])
    if len(parents) != 2 or len(external) != 2:
        return None
    products, operands = {}, {}
    try:
        for node, pid in zip(external, parents):
            fields = state.tasks[pid]["outputs"]["typed_relation"]
            rows = public_rows(state.public_reports.get(pid), fields)
            if not rows or len(rows) != 1:
                return None
            # Conservative: all consumed scalar values must be available.
            if any(v is None or type(v) not in {int, str, float} for v in rows[0].values()):
                return None
            operands[pid] = rows
            products[node] = Relation(tuple(fields), ({"values": rows[0], "support": (pid,)},))
        if not any(left in r[0] for r in operands.values()) or not any(right in r[0] for r in operands.values()):
            return None
        for step in chain:
            inputs = [products[key] for key in step["inputs"]]
            if step["op"] == operation and (len(inputs) != 1 or len(inputs[0].rows) != 1):
                return None
            products[step["id"]] = _apply(step, inputs)
        out = products[task["program_node_id"]]
        if list(out.columns) != [output_field] or len(out.rows) != 1 or set(out.rows[0]["support"]) != set(parents):
            return None
    except (ProgramError, KeyError, ValueError, TypeError, IndexError, ZeroDivisionError):
        return None
    return [r["values"] for r in out.rows], operands, kind


def terminal_claim_invariance(state, scheduling):
    """Release only a final source-free goal whose disputed input is invariant.

    Do not mark the disputed report as correct, register a synthetic task,
    or change the execution ledger. Other required work/conflicts still block.
    """
    tid = state.scene["macro_graph"]["terminal_task_id"]
    repairs = scheduling.get("repair", [])
    if (len(repairs) != 1 or tid in state.public_reports
            or tid in state.current or repairs[0] == tid
            or (set(scheduling.get("ready", [])) | set(scheduling.get("blocked", []))) - {tid}
            or tid not in (set(scheduling.get("ready", [])) | set(scheduling.get("blocked", [])))
            or state.active_public_conflicts() or not hasattr(state, "observable_issues")):
        return None
    affected = repairs[0]
    issues = state.observable_issues()
    if (len(issues) != 1 or issues[0].get("task_id") != affected
            or issues[0].get("kind") != "intra_report_conflict"
            or issues[0].get("issue_type") != "I2"
            or issues[0].get("reported_round") != max(state.public_report_rounds.values(), default=0)):
        return None
    for parent, task in state.tasks.items():
        if parent == tid:
            continue
        if state.public_status(parent) != "done":
            return None
        if parent != affected and (not state.usable(parent, required=set(task["outputs"]["typed_relation"]))
                                   or state.visible_discrepancy(parent)):
            return None
    from .public_goal import replay_goal_invariant_claim
    proof = replay_goal_invariant_claim(state.scene, state.public_reports, affected)
    if not proof or issues[0].get("changed_field") != proof["claim_invariance"]["field"]:
        return None
    from environment.trajectory_synthesis.main.trajectory_builder import _answer_text
    answer = _answer_text({"gold_answer": proof["expected"]})
    if not answer:
        return None
    return {"status": "satisfied", "basis": "public_terminal_goal_invariance",
            "completion_route": "main_local", "completion_supported": True,
            "terminal_task_id": tid, "supporting_task_ids": proof["supporting_task_ids"],
            "public_operands": proof["public_operands"], "relation": proof["relation"],
            "derived_answer": answer, "claim_invariance": proof["claim_invariance"],
            "bypassed_repairs": [affected]}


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


def terminal_nonblocking_completion(state, scheduling, *, diagnostics=None):
    """Prove sufficient goal evidence at the final feedback, not a task ID.

    A completed, delivered terminal output or an independently replayable
    Main-local terminal may suffice. Every current anomaly must have its
    own nonblocking proof. All other work must already be usable.
    """
    def reject(reason):
        if diagnostics is not None:
            diagnostics["nonblocking_completion"] = reason
        return None
    if scheduling.get("repair") or scheduling.get("blocked") or state.active_public_conflicts():
        if diagnostics is not None:
            diagnostics["repair_count"] = len(scheduling.get("repair", []))
            diagnostics["blocked_count"] = len(scheduling.get("blocked", []))
            diagnostics["active_conflict_count"] = len(state.active_public_conflicts())
        return reject("blocking_work_or_conflict")
    tid = state.scene["macro_graph"]["terminal_task_id"]
    ready = set(scheduling.get("ready", []))
    local = tid not in state.public_reports and ready == {tid}
    if ready and not local:
        return reject("necessary_work_still_ready")
    if not hasattr(state, "observable_issues"):
        return reject("no_public_issue_inspector")
    issues = state.observable_issues()
    conflicts = getattr(state, "nonblocking_public_conflicts", lambda: [])()
    proofs = _observed_nonblocking_proofs(issues, conflicts)
    if not proofs:
        return reject("missing_nonblocking_proof")
    covered = {}
    for proof in proofs:
        cross = proof["basis"] in CROSS_NONBLOCKING_BASES
        for endpoint in proof["endpoints"] if cross else [proof]:
            key = endpoint["task_id"]
            consumers = endpoint.get("direct_consumers", [])
            if key not in state.tasks or (cross and not consumers):
                return reject("missing_nonblocking_proof")
            covered.setdefault(key, []).append(consumers)
    proven_tasks = set(covered)
    for parent, task in state.tasks.items():
        if local and parent == tid:
            continue
        required = set(task["outputs"]["typed_relation"])
        if parent != tid and parent in covered:
            # Multiple proofs may concern one task. Retain the union of
            # required fields; an unspecified consumer contract keeps the
            # full handoff live rather than weakening another proof.
            groups = covered[parent]
            if all(groups):
                required = {f for consumers in groups for c in consumers
                            for f in c["required_fields"]}
        if (not required or state.public_status(parent) not in ({"done", "partial"} if parent in proven_tasks else {"done"})
                or not state.usable(parent, required=required)
                or (parent not in proven_tasks and state.visible_discrepancy(parent))):
            return reject("unusable_required_evidence")
    if local:
        result = _local_final_operands(state, tid)
        if result is None:
            return reject("local_goal_not_publicly_replayable")
        rows, operands, relation = result
        route = "main_local"
    else:
        fields = state.tasks[tid]["outputs"]["typed_relation"]
        rows = public_rows(state.public_reports.get(tid), fields)
        if (not rows or any(set(r) != set(fields) or any(v is None for v in r.values()) for r in rows)
                or rows != state.effective_answer()):
            return reject("terminal_output_not_publicly_supported")
        operands, relation, route = {tid: rows}, None, "delivered_terminal"
    # Gold is a veto only, never supplies operands or candidate answer.
    if rows != state.scene["gold_answer"]:
        return reject("independent_answer_validation_failed")
    from environment.trajectory_synthesis.main.trajectory_builder import _answer_text
    answer = _answer_text({"gold_answer": rows})
    if not answer:
        return reject("empty_derived_answer")
    if diagnostics is not None:
        diagnostics["nonblocking_completion"] = "supported"
    return {"status": "satisfied", "basis": "public_terminal_nonblocking_context",
            "completion_route": route,
            "completion_supported": True, "terminal_task_id": tid,
            "supporting_task_ids": list(operands), "public_operands": operands,
            **({"relation": relation} if relation else {}),
            "derived_answer": answer, "bypassed_repairs": [],
            "nonblocking_proofs": proofs}


COMPLETION_BASES = frozenset({
    "public_terminal_rederivation", "public_terminal_nonblocking_context",
    "public_terminal_goal_invariance",
    "public_goal_support", "public_goal_hypothesis_invariance",
})


def _legacy_assess_completion(state, scheduling, *, diagnostics=None):
    """One completion admission entrypoint shared by generation and replay."""
    proof = terminal_derivation(state, scheduling)
    if proof is None:
        proof = terminal_claim_invariance(state, scheduling)
    if proof is not None:
        if diagnostics is not None:
            diagnostics["nonblocking_completion"] = (
                "public_goal_claim_invariance" if proof["basis"] == "public_terminal_goal_invariance"
                else ("public_goal_missing_terminal_resolution" if proof.get("missing_terminal_delivery")
                      else "public_goal_terminal_rederivation")
                if proof.get("resolution_engine") == "public_goal_replay"
                else "legacy_terminal_rederivation")
        return proof
    return terminal_nonblocking_completion(state, scheduling, diagnostics=diagnostics)


def assess_completion(state, scheduling, *, diagnostics=None):
    """Shared goal support; old contracts retain their bounded proof adapters."""
    if state.scene.get("problem_spec", {}).get("macro_plan", {}).get("goal_spec"):
        from environment.evidence_semantics.support import assess_typed_completion
        details = diagnostics if diagnostics is not None else {}
        proof = assess_typed_completion(state, scheduling, diagnostics=details)
        if proof is not None:
            return proof
        reason = details.get("goal_support_status")
        from environment.evidence_semantics.support import assess_invariant_completion
        proof = (assess_invariant_completion(state, scheduling, diagnostics=details)
                 if reason in {"unresolved_required_evidence", "unusable_required_evidence",
                               "uncovered_required_anomaly"} else None)
        if proof is not None:
            if diagnostics is not None:
                diagnostics["nonblocking_completion"] = "public_goal_joint_hypothesis_invariance"
            return proof
        if diagnostics is not None:
            diagnostics["nonblocking_completion"] = "blocking_work_or_conflict"
            diagnostics["repair_count"] = len(scheduling.get("repair", []))
        return None
    return _legacy_assess_completion(state, scheduling, diagnostics=diagnostics)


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
