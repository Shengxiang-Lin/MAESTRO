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


def terminal_derivation(state, scheduling: dict) -> dict | None:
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
    if (tid not in scheduling["repair"] or tid not in state.public_reports
            or state.public_status(tid) != "done"
            or not state.visible_discrepancy(tid)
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
        "The reported final calculation is inconsistent with the earlier "
        "findings. The requested " + assessment["relation"].replace("_", " ").replace("+", " and ")
        + " can be recomputed using the already returned evidence, without another lookup. "
        + 'The returned finding states: "' + quotes[-1] + '".'
    )
    return {"action": "complete", "reasoning": reason,
            "params": {"answer": assessment["derived_answer"]}}
