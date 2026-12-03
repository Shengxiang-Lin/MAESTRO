"""Historical goal-proof adapters for frozen pre-typed references and fixtures.

These bounded proofs are not the decision policy for a current typed Goal Plan.
Keep their behavior for read-only comparison until the fresh production bank is validated.
"""
from __future__ import annotations

import re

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


def legacy_local_terminal(graph: dict) -> bool:
    terminal = next(row for row in graph["tasks"] if row["task_id"] ==
                    graph["terminal_task_id"])
    operations = [step["op"] for step in terminal["operator_chain"]]
    return (
        not terminal["source_ids"]
        and bool(set(operations) & {"derive_comparison", "derive_percentage"})
        and set(operations).issubset({
            "join", "project", "unique",
            "derive_comparison", "derive_percentage",
        })
    )


def legacy_local_answer_supported(scene: dict, delivered: dict,
                             tasks: dict) -> bool:
    """Use *delivered* trusted parent facts, not a private future result."""
    if not legacy_local_terminal(scene["macro_graph"]):
        return False
    terminal_id = scene["macro_graph"]["terminal_task_id"]
    terminal = tasks[terminal_id]
    parents = list(terminal["depends_on"])
    if len(parents) != 2 or not all(p in delivered for p in parents):
        return False
    plan = scene["problem_spec"].get("macro_plan", {})
    kind = plan.get("goal_resolution", {}).get("kind")
    if kind not in ("comparison", "calculation"):
        return False
    values = {}
    for parent in parents:
        row = delivered[parent]
        if len(row["answer"]) != 1:
            return False
        # A value in a private typed Oracle row is NOT sufficient to
        # justify a Main-local calculation: the Sub-Agent must actually
        # have communicated that value in the preceding visible message.
        visible_text = (
            row["finish_result"]["result"] + " " +
            row["finish_result"]["summary"]
        )
        for value in row["answer"][0].values():
            if type(value) is int and not re.search(
                r"(?<!\d)" + re.escape(str(value)) + r"(?!\d)",
                visible_text,
            ):
                return False
        values.update(row["answer"][0])
    first, second = (
        ("metric_a", "metric_b") if kind == "comparison"
        else ("completed_count", "total_count")
    )
    if first not in values or second not in values:
        return False
    from environment.task_construction.planning.goal_resolution import goal_values
    actual = goal_values(kind, values[first], values[second])
    field = plan["goal"]["answer_field"]
    return scene["gold_answer"] == [{field: actual}]


def legacy_visible_answer_supported(scene: dict, delivered: dict,
                             tasks: dict) -> bool:
    """Allow only answer-preserving terminal transforms over visible results.

    In archived Easy plans, an initial Sub-Agent may already identify all
    active Entry labels or the unique top-ranked Entry; a separate
    take/project/unique delegation adds no evidence. Do not generalize this
    to new-source, join, arithmetic, or otherwise nontrivial terminals.
    The comparison uses the *public finish result*, not a private Oracle
    value in the Sub-Agent's structured answer. Gold is only a verifier.
    """
    graph = scene["macro_graph"]
    terminal_id = graph["terminal_task_id"]
    if terminal_id in delivered:
        return False
    terminal = tasks[terminal_id]
    if terminal["source_ids"] or len(terminal["depends_on"]) != 1:
        return False
    operators = [step["op"] for step in terminal["operator_chain"]]
    if not operators or not set(operators).issubset(
        {"take", "project", "unique"}
    ):
        return False
    upstream = terminal["depends_on"][0]
    if upstream not in delivered:
        return False
    answer = scene["gold_answer"]
    if not answer or any(
        set(row) != {"entry_label"} or
        not isinstance(row["entry_label"], str) or
        not re.fullmatch(r"Entry-\d+", row["entry_label"])
        for row in answer
    ):
        return False
    public_result = delivered[upstream]["finish_result"]["result"]
    observed = set(re.findall(r"\bEntry-\d+\b", public_result))
    expected = {row["entry_label"] for row in answer}
    return bool(observed) and observed == expected


def legacy_completion_reasoning(delivered: dict, *,
                                   shortcut: bool,
                                   main_compute: bool) -> str:
    """Phrase completion only from delivered Sub-Agent public feedback."""
    if not delivered:
        raise ValueError("completion_requires_visible_feedback")
    recent = list(delivered.values())[-2:] if main_compute else [
        list(delivered.values())[-1]
    ]
    excerpts = []
    for report in recent:
        finish = report["finish_result"]
        statement = finish["result"].strip().replace("\n", " ")
        # This is a quoted, already-visible Sub-Agent response, not the
        # private target answer or an imagined tool result.
        if statement:
            excerpts.append(statement[:360].rstrip())
    if not excerpts:
        raise ValueError("completion_lacks_public_evidence")
    cited = " ".join('The returned finding states: "' + part + '".'
                     for part in excerpts)
    if shortcut:
        conclusion = (
            "These observations already identify every requested entry. "
            "A further extraction or deduplication delegation would not "
            "add evidence, so I can finish using the reported result."
        )
    elif main_compute:
        conclusion = (
            "The required numerical inputs are now available in the "
            "earlier feedback. Their verified comparison or calculation "
            "determines the requested answer without another lookup."
        )
    else:
        conclusion = (
            "The completed investigation has supplied the requested "
            "finding with its supporting evidence. No additional "
            "Sub-Agent delegation is needed to answer."
        )
    return cited + " " + conclusion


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
    from environment.task_construction.execution.program_ir import Relation, _apply, ProgramError
    scene, task = state.scene, state.tasks[tid]
    plan = scene.get("problem_spec", {}).get("macro_plan", {})
    if plan.get("goal_spec"):
        from .public_goal import replay_public_goal
        proof = replay_public_goal(scene, state.public_reports)
        if proof.get("completion_supported") and proof.get("main_local_recommended"):
            return proof["expected"], proof["public_operands"], proof["relation"]
        return None
    if not legacy_local_terminal(scene["macro_graph"]):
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


def terminal_nonblocking_completion(state, scheduling, *, diagnostics=None):
    """Prove sufficient goal evidence at the final feedback, not a task ID.

    A completed, delivered terminal output or an independently replayable
    Main-local terminal may suffice. Every current anomaly must have its
    own nonblocking proof. All other work must already be usable.
    """
    from .goal_assessment import CROSS_NONBLOCKING_BASES, _observed_nonblocking_proofs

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


def assess_historical_completion(state, scheduling, *, diagnostics=None):
    """Replay the historical completion contract without changing its proofs."""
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
