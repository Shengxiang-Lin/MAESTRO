"""Private, decision-time scoring contracts for Stage-4 Main orchestration.

The returned state is for the REWARD EVALUATOR, never for the Main prompt.
It captures every currently eligible evidence goal, not just the Teacher's
chosen batch. No hidden future answer or injected-fault identity is used.

No LLM calls are made; the snapshot is taken before the Main action is
authored or its Sub-Agent results become available.
"""
from __future__ import annotations

import json
from hashlib import sha256

from environment.evidence_semantics.policy import SEMANTICS_VERSION

from environment.evidence_intervention.runtime.evidence_planning import evidence_assignment, evidence_request

SCHEMA = "maestro.decision_reward_state.v1"


def completion_proof_digest(proof: dict | None) -> str | None:
    """Bind the complete JSON-native proof without storing a second copy."""
    if proof is None:
        return None
    if not isinstance(proof, dict) or not proof:
        raise ValueError("invalid_completion_proof")
    native = json.loads(json.dumps(proof, ensure_ascii=False, allow_nan=False))
    canonical = json.dumps(native, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"), allow_nan=False)
    return sha256(canonical.encode("utf-8")).hexdigest()


def completion_context_matches(state: dict) -> bool:
    """Validate a captured context; primitive scoring states need no context."""
    if "decision_context" not in state:
        return True
    context = state["decision_context"]
    if (not isinstance(context, dict) or context.get("schema") != SEMANTICS_VERSION
            or "completion" in context or "completion_sha256" not in context):
        return False
    proof = state.get("goal_assessment")
    try:
        expected = completion_proof_digest(proof)
    except (TypeError, ValueError):
        return False
    return (context["completion_sha256"] == expected
            and state.get("can_complete") is (proof is not None)
            and state.get("expected_completion_answer") == (proof.get("derived_answer") if proof else None))


def has_reward_state_schema(state: object) -> bool:
    """The persisted reward format is a required evaluator admission check."""
    return isinstance(state, dict) and state.get("schema") == SCHEMA


def is_private_reward_snapshot(state: object, decision_round: int) -> bool:
    """Bind a persisted private snapshot to its exact pre-action round."""
    return (has_reward_state_schema(state) and completion_context_matches(state)
            and state.get("private_only") is True
            and type(state.get("decision_round")) is int
            and state["decision_round"] == decision_round)

# Empirical urgency defaults, not unique correct-action labels.
URGENCY = {
    "verify_conflicting_evidence": 1.0,
    "retry_missing_evidence": 0.95,
    "complete_partial_evidence": 0.88,
    "refresh_dependent_evidence": 0.85,
    "recheck_prior_evidence": 0.70,
    "retrieve_required_evidence": 0.67,
    "derive_from_returned_evidence": 0.63,
}


def capture_decision_state(
    state, *, round_number: int, repairs: list[str],
    ready: list[str], blocked: list[str],
    max_parallel_tasks: int, catalog: dict, model_alias: str,
    event_pending: bool, can_complete: bool,
    goal_assessment: dict | None = None,
) -> dict:
    """Snapshot admissible actions from the same state as the actual planner.

    A private-only repair (not supported by any Main-observable discrepancy)
    makes the reward state UNSCORABLE; it must not force the policy to divine
    a hidden fault. Held future events are not assumed to be observed.
    """
    if round_number < 1 or max_parallel_tasks < 1:
        raise ValueError("invalid decision reward round/parallel cap")
    repair_set = set(repairs)
    bypassed = set()
    if goal_assessment is not None:
        if (not can_complete or repairs or ready
                or not goal_assessment.get("completion_supported")):
            raise ValueError("invalid_goal_completion_state")
        bypassed = set(goal_assessment["bypassed_repairs"])
    public_issue = getattr(state, "public_repair_issue", state.visible_discrepancy)
    dependents = getattr(state, "decision_dependents", state._dependents)
    contested = getattr(state, "contested_dependents", lambda: set())()
    unobservable = []
    for tid in repairs:
        observed_status = state.public_status(tid)
        current = state.current.get(tid)
        issue = public_issue(tid)
        # The current state_machine also uses the private WorkProduct to
        # detect an absent result. If Main was actually sent a DONE report,
        # absence of the private product is NOT itself visible evidence.
        if (observed_status == "done" and current is not None
                and current.product is None):
            issue = None
        # A stale dependent result follows a changed earlier report; this
        # can be inferred from versioned deliveries and the public DAG.
        stale = current is not None and current.status == "stale"
        if not issue and observed_status == "done" and not stale:
            unobservable.append(tid)

    # A newly repaired upstream product cannot be used by a descendant in
    # the very same parallel batch, even if an old partial value looks ready.
    feasible = []
    for tid in dict.fromkeys(repairs + ready):
        if not state.ready(tid):
            continue
        if any(tid in dependents(parent) for parent in repair_set
               if parent != tid):
            continue
        feasible.append(tid)
    # Future-event holds are private to the simulator. If a task is
    # otherwise ready but secretly held, Main has no public way to know it
    # cannot be dispatched yet. Do not grade that decision state.
    released = set(repairs) | set(ready)
    # A proven local final computation requires no delegated execution.
    # Exempt exactly that terminal, not other ready work.
    if (goal_assessment is not None
            and goal_assessment.get("basis") in {"public_terminal_nonblocking_context", "public_goal_support",
                                     "public_goal_hypothesis_invariance"}
            and goal_assessment.get("completion_route") == "main_local"):
        released.add(goal_assessment["terminal_task_id"])
    privately_held_ready = sorted(
        tid for tid in state.tasks
        if tid not in state.current and tid not in released
        and state.ready(tid)
    )
    actions = []
    for tid in feasible:
        task = state.tasks[tid]
        goal = evidence_request(
            state, tid, round_number=round_number, retry=tid in repair_set,
        )
        contract = evidence_assignment(
            state, tid, catalog=catalog, model_alias=model_alias, request=goal,
        )
        operation = goal["operation"]
        if operation not in URGENCY:
            raise ValueError("unrecognized evidence operation")
        # Downstream leverage is a small, bounded tie-breaker, not an excuse
        # to ignore an observed contradiction.
        descendants = len(dependents(tid))
        priority = round(
            URGENCY[operation] * (1.0 + min(0.20, 0.04 * descendants)), 6
        )
        fields = list(dict.fromkeys(goal["target_fields"]))
        if not fields:
            raise ValueError("scorable goal needs an explicit evidence field")
        from environment.task_construction.execution.alternative_access import route_options
        routes = route_options(state.scene, task, catalog)
        actions.append({
            "task_id": tid,
            "operation": operation,
            **({"verification_focus": goal["verification_focus"]}
               if (goal.get("verification_focus") or {}).get("basis") == "contextual_filter_boundary_conflict" else {}),
            "kind": "repair" if tid in repair_set else "new",
            "target_fields": fields,
            "source_ids": list(goal["authorized_source_ids"]),
            "known_identifiers": list(goal["known_identifiers"]),
            "required_parent_fields": goal["required_parent_fields"],
            "depends_on": list(task["depends_on"]),
            "descendants": sorted(dependents(tid)),
            "tools": list(contract["tools"]),
            **({"acquisition_routes": routes} if routes else {}),
            "model": contract["model"],
            "priority": priority,
            "evidence_units": [f"{tid}::{field}" for field in fields],
            **({"repair_scope": goal["repair_scope"]}
               if "repair_scope" in goal else {}),
        })

    # Gold is only permitted in this PRIVATE scorer snapshot. The Main
    # model never receives it; an arbitrary non-empty completion answer
    # must not earn full reward.
    expected_completion = None
    if goal_assessment is not None:
        expected_completion = goal_assessment["derived_answer"]
    elif can_complete:
        from environment.evidence_semantics.support import answer_text
        expected_completion = answer_text(state.scene["gold_answer"])

    from ..inspection.goal_assessment import nonblocking_impacts
    # Completion and delegation use the same witness-bound proof, not a
    # second independent classification inferred from the chosen action.
    impacts = (goal_assessment["nonblocking_proofs"]
               if goal_assessment is not None
               and goal_assessment.get("basis") == "public_terminal_nonblocking_context"
               else nonblocking_impacts(state, repairs))
    return {
        "schema": SCHEMA,
        "decision_round": round_number,
        "max_parallel_tasks": max_parallel_tasks,
        "can_complete": bool(can_complete),
        "expected_completion_answer": expected_completion,
        "event_pending": bool(event_pending),
        "scorable": not unobservable and not privately_held_ready,
        "unobservable_private_repairs": sorted(unobservable),
        "unobservable_event_held_ready": privately_held_ready,
        "actionable": actions,
        "blocked_task_ids": sorted(set(blocked) | contested),
        "public_conflict_blocked_task_ids": sorted(contested),
        "completed_task_ids": sorted(tid for tid in state.current
                                   if tid not in repair_set and tid not in bypassed),
        "eligible_task_count": len(actions),
        **({"goal_assessment": goal_assessment} if goal_assessment is not None else {}),
        **({"goal_impact": impacts} if impacts else {}),
        "source": "pre_action_execution_state",
        "private_only": True,
    }


def capture_context(state, context, *, round_number, max_parallel_tasks,
                    catalog, model_alias):
    snapshot = capture_decision_state(
        state, round_number=round_number, repairs=context.repairs, ready=context.ready,
        blocked=context.blocked, max_parallel_tasks=max_parallel_tasks, catalog=catalog,
        model_alias=model_alias, event_pending=False, can_complete=context.completion is not None,
        goal_assessment=context.completion)
    context_record = context.as_dict()
    context_record['completion_sha256'] = completion_proof_digest(context_record.pop('completion'))
    snapshot['decision_context'] = context_record
    if not completion_context_matches(snapshot):
        raise ValueError('decision_context_completion_mismatch')
    snapshot['decision_semantics_version'] = SEMANTICS_VERSION
    # Reward snapshots cross an actual JSON persistence boundary. Internal
    # conflict keys may be tuples (including nested tuples); publish their
    # JSON-native representation now, before any strict replay comparison.
    # Preserve array order and all values; never sort or discard evidence.
    return json.loads(json.dumps(snapshot, ensure_ascii=False, allow_nan=False))
