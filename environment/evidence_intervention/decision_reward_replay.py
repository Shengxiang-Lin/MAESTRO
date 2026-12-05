"""Rebuild decision-time reward snapshots from received one-turn reports.

This does NOT invoke any LLM or rerun faulty Tool/Sub-Agent generations.
It replays *logged* attempt versions and actually delivered public reports.
Every reconstructed action batch is checked against the recorded Main
decision audit. On any mismatch it fails closed; no teacher-only shortcut.

Inputs are private journal files and original Stage-1 scenes. Output is the
same private decision_reward_states.jsonl as the new Stage-4 publisher.
"""
from __future__ import annotations

from copy import deepcopy

from environment.task_construction.execution.program_ir import Relation
from environment.task_construction.execution import program_ir
from environment.evidence_intervention.state_machine import Attempt, ExecutionState
from environment.evidence_intervention.trajectory_builder import source_catalog


def _rehydrate(state, task_id, report, round_number, audit, positions):
    """Load one already executed Attempt; never call run_attempt/fault generator."""
    history = audit["runtime"]["attempt_versions"].get(task_id, [])
    pos = positions.get(task_id, 0)
    if pos >= len(history):
        raise ValueError("journal missing audited task attempt " + task_id)
    item = history[pos]
    if item["version"] != pos + 1:
        raise ValueError("audited attempt version is not monotone")
    runtime = deepcopy(item["runtime"])
    # Recompute visible diagnostics only from the reports Main received
    # before this one pending decision.
    runtime.pop("visible_issue", None)
    runtime.pop("cross_source_recheck_requested", None)
    runtime.pop("history_conflict_recheck_requested", None)
    state._public_conflict_cache = None
    original_status = runtime.get("status")
    if original_status not in {"done", "missing", "partial", "disputed"}:
        raise ValueError("audited original status missing/unknown")
    product = None
    if original_status != "missing":
        rows = item["rows"]
        fields = state.tasks[task_id]["outputs"]["typed_relation"]
        product = Relation(
            tuple(fields),
            tuple({
                "values": deepcopy(row["values"]),
                "support": tuple(row["source_fact_refs"]),
            } for row in rows),
        )
    before = state.current.get(task_id)
    previous_delivered = (
        state.communicated_product(task_id) if before is not None else None
    )
    attempt = Attempt(
        task_id=task_id, version=item["version"], status=original_status,
        product=product, available_fields=tuple(runtime["available_fields"]),
        used_parent_versions=dict(item["used_parent_versions"]),
        runtime=runtime, cost=item["cost"],
    )
    state.current[task_id] = attempt
    state.attempts[task_id].append(attempt)
    state.total_cost += attempt.cost
    positions[task_id] = pos + 1
    if before is not None:
        after_delivered = state.communicated_product(task_id)
        if program_ir.relation_rows(previous_delivered) != program_ir.relation_rows(after_delivered):
            for child in state._dependents(task_id):
                if child in state.current and state.current[child].status != "stale":
                    state.current[child].status = "stale"
        # Equivalent retry leaves already computed descendants untouched.
    if report is not None:
        state.set_public_report(task_id, report, round_number=round_number)
    return attempt


def replay_reward_states(scene, episode, audit, *,
                         max_parallel_tasks=4, max_retries=1,
                         model_alias="model_1", witness_audit=None):
    """Recreate the one decision-time state; never execute a future batch."""
    _, snapshot = replay_decision_context(
        scene, episode, audit, max_parallel_tasks=max_parallel_tasks,
        max_retries=max_retries, model_alias=model_alias, witness_audit=witness_audit,
    )
    return [snapshot]


def replay_decision_context(scene, episode, audit, *,
                            max_parallel_tasks=4, max_retries=1,
                            model_alias="model_1", witness_audit=None):
    """Private received-state replay shared by evaluation and offline continuation."""

    if episode["task_id"] != scene["task_id"]:
        raise ValueError("scene/episode mismatch")
    if episode.get("format") != "maestro_untrusted_single_turn.v1":
        raise ValueError("reward_replay_requires_single_turn_episode")
    fork = episode["branch_round"]
    if audit["branch_round"] != fork or audit.get("decision_unit") != "single_turn":
        raise ValueError("private audit single-turn fork mismatch")
    decisions = [
        d for d in audit["decision_audit"]
        if d.get("decision_kind") in {"delegate", "complete"}
    ]
    if len(decisions) != 1 or decisions[0].get("round") != fork:
        raise ValueError("single_turn_requires_one_teacher_decision")
    graph = scene["macro_graph"]
    state = ExecutionState(scene, reviewed_reports={})
    positions = {}
    catalog = source_catalog(scene)
    prior_round = 0
    state.cross_source_checks_enabled = True
    for step in episode["trajectory"]:
        rnd = step.get("attempt")
        if type(rnd) is not int or rnd <= prior_round:
            raise ValueError("nonmonotone replay timeline")
        prior_round = rnd
        if step.get("action") not in {"delegate_task", "complete"}:
            raise ValueError("single_turn_replay_invalid_action")
        result = step.get("result") or {}
        returned = result.get("subtask_results")
        if rnd < fork:
            if step["action"] != "delegate_task":
                raise ValueError("single_turn_prefix_disallows_terminal_action")
            if rnd > len(graph["reference_waves"]):
                raise ValueError("prefix round beyond reference waves")
            task_ids = graph["reference_waves"][rnd - 1]
            if not isinstance(returned, list) or len(returned) != len(task_ids):
                raise ValueError("replay report/decision cardinality mismatch")
            for tid, report in zip(task_ids, returned):
                if not isinstance(report, dict):
                    raise ValueError("replay report is not an object")
                _rehydrate(state, tid, report, rnd, audit, positions)
            continue

        if rnd != fork or step is not episode["trajectory"][-1]:
            raise ValueError("single_turn_has_future_decision")
        chosen = decisions[0]
        from environment.evidence_semantics.decision import analyze_decision
        from environment.evidence_intervention.rewards.decision_reward_state import capture_context
        context = analyze_decision(state, max_retries=max_retries)
        assessment = context.completion
        if step["action"] == "complete":
            if (chosen["decision_kind"] != "complete" or chosen.get("task_ids")
                    or result or assessment is None
                    or step.get("params") != {"answer": assessment["derived_answer"]}):
                raise ValueError("single_turn_completion_not_publicly_supported")
            from environment.evidence_semantics.support import validate_public_goal
            if assessment.get("expected") is not None and not validate_public_goal(scene, assessment):
                raise ValueError("public_goal_private_admission_failed")
            snapshot = capture_context(
                state, context, round_number=rnd, max_parallel_tasks=max_parallel_tasks,
                catalog=catalog, model_alias=model_alias)
            if witness_audit is not None:
                witness_audit.update({
                    "replayed_requests": [],
                    "observable_issue_snapshots": [{"decision_round": rnd,
                        "issues": state.observable_issues(), "private_only": True}],
                    "runtime": {"detected_conflicts": state.active_public_conflicts()},
                })
            return state, snapshot
        if (chosen["decision_kind"] != "delegate" or result.get("pending") is not True
                or returned != []):
            raise ValueError("single_turn_pending_batch_has_future_result")
        if assessment is not None:
            raise ValueError("single_turn_dispatch_after_public_goal_satisfied")
        repairs = context.repairs
        snapshot = capture_context(
            state, context, round_number=rnd, max_parallel_tasks=max_parallel_tasks,
            catalog=catalog, model_alias=model_alias)
        allowed = {x["task_id"] for x in snapshot["actionable"]}
        if not set(chosen["task_ids"]) <= allowed:
            raise ValueError(
                "teacher batch unavailable in replay state: " +
                repr(sorted(set(chosen["task_ids"]) - allowed))
            )
        if witness_audit is not None:
            from .runtime.evidence_planning import evidence_request
            witness_audit["replayed_requests"] = [
                evidence_request(state, tid, round_number=rnd, retry=tid in repairs)
                for tid in chosen["task_ids"]
            ]
            witness_audit.update({
                "observable_issue_snapshots": [{
                    "decision_round": rnd, "issues": state.observable_issues(),
                    "private_only": True,
                }],
                "runtime": {"detected_conflicts": state.active_public_conflicts()},
            })
        return state, snapshot
    raise ValueError("single_turn_missing_pending_decision")


def refresh_visible_claim_supervision(
    scene: dict, episode: dict, audit: dict, *,
    observed_rounds: set[int] | None = None,
) -> None:
    """Recompute teacher-only evidence state from FINAL Main-visible reports.

    Preliminary simulation text and finalized Sub-Agent prose are not
    interchangeable. If Main review rejects an action, only reports
    received before that failure may contribute to the diagnostic state.
    """
    from .inspection.visible_claim_state import audit_visible_claim_states

    fork = audit["branch_round"]
    plan = {d["round"]: d["task_ids"]
            for d in audit.get("decision_audit", [])
            if d.get("decision_kind") == "delegate"}
    waves = scene["macro_graph"]["reference_waves"]
    bindings, visible_steps = {}, []
    for step in episode["trajectory"]:
        if step.get("action") != "delegate_task":
            continue
        if (step.get("result") or {}).get("pending"):
            # Single-turn mode has a next action, not a returned batch.
            continue
        number = step["attempt"]
        if observed_rounds is not None and number not in observed_rounds:
            continue
        if number < fork:
            ids = waves[number - 1]
        else:
            ids = plan[number]
        bindings[number] = ids
        visible_steps.append(step)
    audit["visible_claim_state"] = audit_visible_claim_states(
        scene, visible_steps, task_ids_by_round=bindings,
    )


def _replay_received_witness(scene, episode, audit, *, model_alias):
    """Use the frozen generation settings for every reviewed-state replay."""
    from .scenario.single_turn_selection import current_public_witness
    from .scenario.observable_scenarios import classify_observable_scenario

    settings = audit.get("decision_reward_settings") or {}
    witness = {"fault_events_applied": audit.get("fault_events_applied", [])}
    states = replay_reward_states(
        scene, episode, audit,
        max_parallel_tasks=settings.get("max_parallel_tasks", 4),
        max_retries=settings.get("max_retries", 1),
        model_alias=settings.get("model_alias", model_alias),
        witness_audit=witness,
    )
    issues, conflicts = current_public_witness(witness, audit["branch_round"])
    return states, witness, issues, classify_observable_scenario(issues, conflicts)


def replay_reviewed_witness(scene, episode, audit, *, selected_realization, model_alias):
    """One private replay implementation for pre-review and publication."""
    from .scenario.single_turn_selection import admissible_realization, joint_accessibility
    from environment.task_construction.execution.evidence_tools import require_current_execution_tool_contract

    require_current_execution_tool_contract(scene)

    fork = audit["branch_round"]
    states, witness, issues, realized = _replay_received_witness(
        scene, episode, audit, model_alias=model_alias,
    )
    original_states = audit.get("decision_reward_states") or []
    if len(original_states) == len(states) == 1 and (
            original_states[0].get("goal_impact", []) != states[0].get("goal_impact", [])):
        raise ValueError("reviewed_goal_impact_changed")
    accessibility = joint_accessibility(
        issues, episode, scene["macro_graph"]["reference_waves"][fork - 2], fork,
    )
    if (not admissible_realization(realized)
            or realized["scenario_id"] != selected_realization["scenario_id"]
            or (realized["scenario_id"] == "II3" and any(
                row["accessibility"] == "report_local" for row in accessibility))):
        raise ValueError("reviewed_report_lost_target_public_witness")
    if len(states) != 1 or not states[0].get("scorable"):
        raise ValueError("reviewed_decision_state_not_publicly_scorable")
    # A retained scenario label alone is insufficient. Verify the
    # exact planned operation, fields and claim focus still follow
    # from final reports. Group per-field requests by original slot.
    planned = {}
    for plan in audit.get("evidence_plan", []):
        if plan["round"] != fork:
            continue
        for request in plan["evidence_requests"]:
            tid = request["execution_binding"]["macro_task_id"]
            planned.setdefault(tid, []).append(request)
    replayed = {req["execution_binding"]["macro_task_id"]: req
                for req in witness["replayed_requests"]}
    if set(planned) != set(replayed):
        raise ValueError("reviewed_dispatch_binding_changed")
    for tid, group in planned.items():
        actual = replayed[tid]
        fields = {f for req in group for f in req["target_fields"]}
        if fields != set(actual["target_fields"]):
            raise ValueError("reviewed_evidence_need_changed")
        for req in group:
            if req["operation"] != actual["operation"]:
                raise ValueError("reviewed_evidence_operation_changed")
            before, after = req.get("verification_focus") or {}, actual.get("verification_focus") or {}
            if any(before.get(k) != after.get(k)
                   for k in ("subject", "attribute", "basis")):
                raise ValueError("reviewed_verification_focus_changed")
    return states, witness, accessibility



def refresh_received_decision(scene, episode, audit, *, model_alias):
    """Rebind the decision and scenario to FINAL reviewed public reports.

    The preliminary simulation is a capacity estimate. Before Main review,
    accepted report prose may expose a different observable anomaly family.
    Reclassification is allowed only after the same action independently replays;
    missing witnesses, changed required work and unsafe completion still fail.
    """
    from .scenario.single_turn_selection import current_public_witness, admissible_realization
    from .scenario.observable_scenarios import classify_observable_scenario

    states, witness, _, realized = _replay_received_witness(
        scene, episode, audit, model_alias=model_alias,
    )
    if not admissible_realization(realized):
        raise ValueError("reviewed_report_lost_public_witness")
    result = deepcopy(audit)
    old_issues, old_conflicts = current_public_witness(audit, audit["branch_round"])
    result["pre_review_realization"] = classify_observable_scenario(old_issues, old_conflicts)
    result["observable_issue_snapshots"] = witness["observable_issue_snapshots"]
    result["runtime"]["detected_conflicts"] = witness["runtime"]["detected_conflicts"]
    result["decision_reward_states"] = states
    result["selected_realization"] = realized
    return result
