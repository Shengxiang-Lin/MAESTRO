"""Conservative impact partition shared by benign and untrusted sampling.

An observable discrepancy is not itself evidence of a necessary repair.
An invariance label requires an explicit irrelevance proof AND a legal
unchanged canonical dispatch. Adaptation requires a publicly justified
repair or a proved changed completion. Unknown cases are not positives.
"""
from __future__ import annotations

from ..orchestration.action_binding import bind_tasks
from ..rewards.decision_reward_state import completion_context_matches
from environment.evidence_semantics.policy import SEMANTICS_VERSION

PARTITIONS = ("all", "goal_preserving", "goal_disrupting")


def dispatch_contracts(bound):
    """Task identity, operation, tool, model and authorized acquisition route."""
    return {r["task_id"]: (r["operation"], r["tools"], r["model"],
                           r.get("selected_acquisition_route"))
            for r in bound["selected"]}


def preserving_anchor_binding(old, state, issues, conflicts):
    """Prove that the clean delegation remains admissible in the new state.

    This is not an equality-to-Gold or a fault-type shortcut. In particular,
    a repair, absent proof or unavailable parent cannot be bypassed merely
    to obtain a preserving example. No preference over other legal waves
    is necessary to establish that this particular wave is still legal.
    """
    from environment.evidence_semantics.support import bind_nonblocking_witnesses
    if old.get("action") != "delegate_task":
        return None, "anchor_not_delegation"
    if state.get("scorable") is not True or state.get("can_complete"):
        return None, "anchor_state_unscorable_or_complete"
    if not completion_context_matches(state):
        return None, "decision_context_completion_mismatch"
    context = state.get("decision_context") or {}
    if (context.get("repairs") or
            any(row["kind"] == "repair" for row in state["actionable"]) or
            state.get("public_conflict_blocked_task_ids")):
        return None, "repair_or_conflict_required"
    if not bind_nonblocking_witnesses(issues, conflicts, state.get("goal_impact") or []):
        return None, "nonblocking_witness_not_certified"
    tasks = old.get("params", {}).get("tasks", [])
    original = bind_tasks(tasks, state)
    if not original.get("valid"):
        return None, "anchor_binding:" + str(original.get("reason"))
    if len(original["task_ids"]) > state.get("max_parallel_tasks", len(tasks)):
        return None, "anchor_parallel_cap_exceeded"
    if any(row["kind"] != "new" for row in original["selected"]):
        return None, "anchor_contains_repair"
    return original, "anchor_admissible"


def decision_impact(canonical, episode, audit):
    """Assess the actual one-step decision against its frozen clean anchor.

    No hidden answer or fault kind is used to infer irrelevance. The
    supported nonblocking proofs come from the public goal assessment.
    Keep six observable scenario labels orthogonal to this partition.
    """
    unknown = "unclassified"
    if not isinstance(canonical, dict) or not isinstance(episode, dict):
        return unknown
    rnd = audit.get("branch_round")
    if type(rnd) is not int or rnd < 2:
        return unknown
    if (canonical.get("task_id") != episode.get("task_id")
            or not canonical.get("clean_reference_id")
            or canonical["clean_reference_id"] != episode.get("clean_reference_id")
            or audit.get("trusted_prior_history_preserved") is not True):
        return unknown
    old = [s for s in canonical["trajectory"] if s.get("attempt") == rnd]
    new = [s for s in episode["trajectory"] if s.get("attempt") == rnd]
    states = audit.get("decision_reward_states") or []
    if len(old) != 1 or len(new) != 1 or len(states) != 1:
        return unknown
    old, new, state = old[0], new[0], states[0]
    if state.get("scorable") is not True or state.get("decision_round") != rnd:
        return unknown
    from environment.evidence_semantics.support import bind_nonblocking_witnesses
    from ..scenario.single_turn_selection import current_public_witness
    issues, conflicts = current_public_witness(audit, rnd)
    if not issues and not conflicts:
        return unknown
    # V2 partitions compare the frozen action's support, not the teacher's
    # preference for repair. Completion has an action-independent public proof.
    if not completion_context_matches(state):
        return unknown
    context = state.get("decision_context") or {}
    if context.get("schema") == SEMANTICS_VERSION:
        proof = state.get("goal_assessment")
        effect = (context.get('diagnostics') or {}).get('evidence_effect') or {}
        if (old.get('action') == 'complete' and new.get('action') == 'delegate_task'
                and effect.get('outcome') in {'unknown', 'not_certified'}
                and effect.get('reason') != 'required_delivery_unmet'):
            # An unbound/unsupported counterfactual is not proof of necessity.
            return unknown
        if (new.get("action") == "complete" and proof is not None
                and proof.get("semantics_version") == SEMANTICS_VERSION):
            from environment.evidence_semantics.support import completion_covers_witnesses
            if (not completion_covers_witnesses(proof, issues, conflicts)
                    or state.get("expected_completion_answer") != proof.get("derived_answer")):
                return unknown
            if (state.get("can_complete") is not True or context.get("repairs")
                    or context.get("blocked") or context.get("conflicts")
                    or new.get("params") != {"answer": proof.get("derived_answer")}):
                return unknown
            if old.get("action") == "complete" and old.get("params") == new.get("params"):
                return "goal_preserving"
            # A newly available shortcut is not itself evidence that an anomaly
            # forced adaptation. Keep optional improvements out of this bank.
            return unknown
        if new.get("action") == "delegate_task" and old.get("action") == "delegate_task":
            original = bind_tasks(old.get("params", {}).get("tasks", []), state)
            if original.get("valid") and any(r.get("kind") == "repair"
                                               for r in state.get("actionable", [])):
                return unknown
    if new.get("action") == "complete":
        proof = state.get("goal_assessment") or {}
        if (old.get("action") == "delegate_task" and state.get("can_complete") is True
                and proof.get("completion_supported") is True
                and proof.get("basis") == "public_terminal_rederivation"
                and new.get("params") == {"answer": proof.get("derived_answer")}
                and state.get("expected_completion_answer") == proof.get("derived_answer")):
            return "goal_disrupting"
        if (old.get("action") == "complete"
                and proof.get("basis") == "public_terminal_nonblocking_context"
                and state.get("can_complete") is True and proof.get("completion_supported") is True
                and not state.get("actionable") and not state.get("blocked_task_ids")
                and not state.get("event_pending") and not state.get("public_conflict_blocked_task_ids")
                and bind_nonblocking_witnesses(issues, conflicts, proof.get("nonblocking_proofs", []))
                and old.get("params") == new.get("params") == {"answer": proof.get("derived_answer")}
                and state.get("expected_completion_answer") == proof.get("derived_answer")):
            return "goal_preserving"
        # A final arithmetic report can be wrong while the already
        # received operands still independently establish the same answer.
        # The public derivation must cover the actual terminal anomaly.
        # Equality with the clean answer alone is never enough.
        terminal = proof.get("terminal_task_id")
        if (old.get("action") == "complete" and terminal
                and state.get("can_complete") is True and not state.get("actionable")
                and not state.get("public_conflict_blocked_task_ids")
                and not state.get("blocked_task_ids") and not state.get("event_pending")
                and proof.get("completion_supported") is True
                and proof.get("basis") == "public_terminal_rederivation"
                and proof.get("bypassed_repairs") == [terminal]
                and proof.get("supporting_task_ids") and proof.get("public_operands")
                and set(proof["supporting_task_ids"]) == set(proof["public_operands"])
                and isinstance(proof.get("derived_answer"), str) and proof["derived_answer"]
                and old.get("params") == new.get("params") == {"answer": proof["derived_answer"]}
                and state.get("expected_completion_answer") == proof["derived_answer"]
                and issues and not conflicts
                and all(i.get("task_id") == terminal for i in issues)):
            return "goal_preserving"
        return unknown
    if new.get("action") != "delegate_task" or state.get("can_complete"):
        return unknown
    binding = bind_tasks(new.get("params", {}).get("tasks", []), state)
    if not binding.get("valid"):
        return unknown
    selected = binding["selected"]
    # A scored repair has a public witness (capture_decision_state rejects
    # privately necessary but unobservable repairs). Require an actual
    # repair in the teacher batch, not merely a change in scheduling order.
    if any(row["kind"] == "repair" for row in selected):
        # A failed nonblocking proof is not positive evidence of disruption.
        # Typed supplemental issues need an independently established live
        # goal witness before entering the disruptive bank. For now abstain.
        contextual = [i for i in issues if i.get("contextual_issue")]
        if contextual:
            from ..orchestration.action_binding import mentions_field
            repairs = {r["task_id"]: (r, assignment) for r, assignment in zip(selected, new["params"]["tasks"])
                       if r["kind"] == "repair"}
            for issue in contextual:
                proof = issue.get("goal_disruption") or {}
                repair, assignment = repairs.get(issue.get("task_id"), ({}, {}))
                focus = repair.get("verification_focus") or {}
                if (proof.get("basis") != "public_native_filter_boundary_conflict"
                        or proof.get("decision_effect") != "verification_required"
                        or proof.get("contextual_issue") != issue["contextual_issue"]
                        or repair.get("operation") != "verify_conflicting_evidence"
                        or focus.get("attribute") != issue["contextual_issue"]["field"]
                        or focus.get("subject") != issue["contextual_issue"]["subject"]
                        or not mentions_field(assignment.get("task_instruction", ""), focus["attribute"])):
                    return unknown
        return "goal_disrupting"
    original, _ = preserving_anchor_binding(old, state, issues, conflicts)
    if original is None or set(original["task_ids"]) != set(binding["task_ids"]):
        return unknown
    # Alternative endpoint choices and task/tool bindings must also agree.
    if dispatch_contracts(original) != dispatch_contracts(binding):
        return unknown
    return "goal_preserving"
