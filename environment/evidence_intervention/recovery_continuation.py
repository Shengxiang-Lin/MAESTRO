"""Bounded, executable post-decision diagnostics on an isolated received state.

A continuation is NOT another accepted single-turn training row. We execute
the actual selected evidence requests after validating the pending action.
Where a visible conflict admits two legal source rechecks, we also evaluate
each alternative on a separate copy of the same pre-action state. No future
report or outcome can affect the original decision or its reward snapshot.
"""
from __future__ import annotations

from copy import deepcopy

from .decision_reward_replay import replay_decision_context
from .inspection.historical_completion import terminal_derivation
from .inspection.joint_evidence import public_rows
from .orchestration.action_binding import bind_tasks
from .rewards.decision_reward_state import capture_decision_state
from .runtime.evidence_planning import plan_evidence_batch, schedule_evidence_requests
from .runtime.faults import Fault
from .state_machine import deterministic_report
from .trajectory_builder import batch_has_independent_dependencies
from environment.trajectory_synthesis.main.prompt_renderer import source_catalog
from environment.trajectory_synthesis.main.trajectory_builder import _answer_text
from environment.trajectory_synthesis.main.action.assignment import proposed_template_action


def alternative_recheck_batches(state, snapshot, chosen):
    """At most two different-source rechecks of ONE observable disputed claim.

    The frozen allowed actions and actual public conflict must support both
    peers. Source scopes must be distinct; this is not an independence proof
    and does not presume either reported value is correct. No new access
    permission, lookup key or unseen source is invented.
    """
    options = {opt["task_id"]: opt for opt in snapshot["actionable"]
               if opt["kind"] == "repair"
               and opt["operation"] == "verify_conflicting_evidence"}
    for event in state.active_public_conflicts():
        peers = sorted(set(event["compared_parent_tasks"]))
        if (len(peers) != 2 or not set(peers) <= options.keys()
                or not set(peers) & set(chosen)):
            continue
        a, b = (set(options[tid]["source_ids"]) for tid in peers)
        if a and b and not a & b:
            return [[tid] for tid in peers if [tid] != chosen]
    return []


def _next_contract(state, *, rnd, max_parallel_tasks, max_retries, model_alias, max_cost):
    """Derive the next admissible contract only AFTER the returned batch."""
    scheduling = state.scheduling_state()
    goal = terminal_derivation(state, scheduling, allow_missing=True)
    graph = state.scene["macro_graph"]
    tid = graph["terminal_task_id"]
    report = state.public_reports.get(tid)
    # Ordinary completion needs a delivered, parseable terminal result.
    # A private effective_answer() alone cannot establish a public answer.
    public_answer = None
    if (not scheduling["repair"] and not scheduling["ready"]
            and report is not None and state.public_status(tid) == "done"):
        rows = public_rows(report, state.tasks[tid]["outputs"]["typed_relation"])
        if rows and rows == state.effective_answer() and rows == state.scene["gold_answer"]:
            public_answer = _answer_text({"gold_answer": rows})
    if goal is not None:
        public_answer = goal["derived_answer"]
    eligible_repairs = [t for t in scheduling["repair"]
                        if len(state.attempts[t]) <= max_retries and state.ready(t)]
    ready = [t for t in scheduling["ready"] if t not in eligible_repairs]
    # Do not label an exhausted unresolved state as completed or safe.
    unresolved = set(scheduling["repair"]) - set(eligible_repairs)
    if unresolved and goal is None:
        return {"status": "unresolved_repair_budget", "action": None,
                "remaining_repairs": sorted(scheduling["repair"])}
    if public_answer is not None:
        snapshot = capture_decision_state(
            state, round_number=rnd, repairs=[], ready=[], blocked=[],
            max_parallel_tasks=max_parallel_tasks, catalog=source_catalog(state.scene),
            model_alias=model_alias, event_pending=False, can_complete=True,
            goal_assessment=goal,
        )
        return {"status": "completion_supported",
                "reward_state": snapshot,
                "action": {"action": "complete", "params": {"answer": public_answer}},
                "remaining_repairs": sorted(scheduling["repair"])}
    catalog = source_catalog(state.scene)
    snapshot = capture_decision_state(
        state, round_number=rnd, repairs=eligible_repairs, ready=ready,
        blocked=scheduling["blocked"], max_parallel_tasks=max_parallel_tasks,
        catalog=catalog, model_alias=model_alias, event_pending=False,
        can_complete=False,
    )
    if not snapshot["scorable"]:
        return {"status": "unscorable_next_state", "action": None,
                "remaining_repairs": sorted(scheduling["repair"])}
    batch, _, assignments = schedule_evidence_requests(
        state, repairs=eligible_repairs, ready=ready, round_number=rnd,
        max_parallel_tasks=max_parallel_tasks, catalog=catalog, model_alias=model_alias,
    )
    if batch and state.total_cost + sum(1 + 2 * len(state.tasks[t]["source_ids"]) for t in batch) > max_cost:
        return {"status": "next_execution_budget_exhausted", "action": None,
                "remaining_repairs": sorted(scheduling["repair"])}
    for item in assignments:
        item.pop("grouped_request_ids")
    return {
        "status": ("repair_required" if eligible_repairs else "normal_progression")
                  if batch else "no_supported_next_action",
        "action": proposed_template_action(assignments) if batch else None,
        "remaining_repairs": sorted(scheduling["repair"]),
        "next_task_ids": batch,
        "reward_state": snapshot,
    }


def execute_received_batch(received, batch, assignments, *, rnd, settings,
                           max_cost, repeat_missing=None, report_renderer=None):
    """Return isolated executed state and audit; never mutate the received prefix."""
    state = deepcopy(received)
    if not batch or len(batch) != len(assignments) or len(set(batch)) != len(batch):
        raise ValueError("invalid_continuation_batch")
    if not batch_has_independent_dependencies(state, batch):
        raise ValueError("continuation_batch_dependency_violation")
    if len(batch) > settings["max_parallel_tasks"]:
        raise ValueError("continuation_parallel_cap")
    cost = sum(1 + 2 * len(state.tasks[tid]["source_ids"]) for tid in batch)
    if state.total_cost + cost > max_cost:
        return None, {"status": "execution_budget_exhausted", "task_ids": list(batch),
                      "returned": [], "next": None}
    returned = []
    old_versions = {tid: state.current[tid].version if tid in state.current else 0
                    for tid in batch}
    for index, (tid, assignment) in enumerate(zip(batch, assignments)):
        # A second missing outcome is an explicit executed fault, not an
        # assumed future report. No fault is added to other batch members.
        fault = Fault(tid, "missing") if tid == repeat_missing else None
        from environment.task_construction.execution.alternative_access import (
            route_options, choose_route, task_for_route,
        )
        task = state.tasks[tid]
        routes = route_options(state.scene, task, source_catalog(state.scene))
        route = choose_route(routes, assignment["task_instruction"], assignment["tools"])
        if route is None:
            raise ValueError("continuation_unbound_acquisition_route")
        attempt = state.register(tid, fault=fault, acquisition_route=route)
        renderer = report_renderer or deterministic_report
        report = renderer(
            task_for_route(state.scene, task, route), attempt, instruction=assignment["task_instruction"],
            model_alias=assignment["model"],
        )
        report.pop("_report_mode", None)
        report["subtask_index"] = index
        state.set_public_report(tid, report, round_number=rnd)
        returned.append(report)
    next_contract = _next_contract(state, rnd=rnd + 1, max_cost=max_cost, **settings)
    return state, {
        "status": "executed",
        "task_ids": list(batch),
        "returned": returned,
        "attempt_versions": {tid: [old_versions[tid], state.current[tid].version] for tid in batch},
        **({"selected_acquisition_routes": {tid: state.current[tid].runtime["acquisition_route"]
              for tid in batch if "acquisition_route" in state.current[tid].runtime}}
           if any("acquisition_route" in state.current[tid].runtime for tid in batch) else {}),
        "added_cost": state.total_cost - received.total_cost,
        "invalidations": state.invalidations[len(received.invalidations):],
        "revalidations": state.revalidations[len(received.revalidations):],
        "next": next_contract,
    }


def simulate_recovery_continuation(scene, episode, audit, *, max_rounds=16, max_cost=80,
                                   include_alternatives=True, include_failed_retry=True):
    """Execute a pending reviewed batch, then construct an offline next contract.

    Returned results are deterministic simulator observations, not
    LLM-reviewed Sub-Agent reports. The returned object is private diagnostic
    data; no publication or SFT/GRPO promotion is performed here.
    """
    settings = dict(audit["decision_reward_settings"])
    state, snapshot = replay_decision_context(scene, episode, audit, **settings)
    rnd = episode["branch_round"]
    action = episode["trajectory"][-1]
    base = {"private_only": True, "release_policy": "diagnostic_only",
            "task_id": scene["task_id"], "fork_round": rnd, "branches": {}}
    if action["action"] != "delegate_task":
        return {**base, "status": "not_delegation"}
    if not snapshot["scorable"] or rnd >= max_rounds:
        return {**base, "status": "unscorable_or_round_budget"}
    chosen = audit["decision_audit"][0]["task_ids"]
    assignments = action["params"]["tasks"]
    bound = bind_tasks(assignments, snapshot)
    if not bound["valid"] or bound["task_ids"] != chosen:
        return {**base, "status": "pending_action_binding_failed"}
    repairs = [tid for tid in chosen if any(o["task_id"] == tid and o["kind"] == "repair"
                                            for o in snapshot["actionable"])]
    if not repairs:
        return {**base, "status": "not_recovery"}
    result = {**base, "status": "simulated"}
    _, result["branches"]["reference"] = execute_received_batch(
        state, chosen, assignments, rnd=rnd, settings=settings, max_cost=max_cost)
    if include_failed_retry:
        # Pick the first *publicly selected* repair, not the hidden fault.
        _, result["branches"]["missing_retry"] = execute_received_batch(
            state, chosen, assignments, rnd=rnd, settings=settings, max_cost=max_cost,
            repeat_missing=repairs[0])
    if include_alternatives:
        for i, batch in enumerate(alternative_recheck_batches(state, snapshot, chosen), 1):
            _, alternative = plan_evidence_batch(
                state, batch, round_number=rnd, repairs=batch,
                catalog=source_catalog(scene), model_alias=settings["model_alias"])
            for item in alternative:
                item.pop("grouped_request_ids")
            _, result["branches"][f"alternate_recheck_{i}"] = execute_received_batch(
                state, batch, proposed_template_action(alternative)["params"]["tasks"],
                rnd=rnd, settings=settings,
                max_cost=max_cost)
    return result
