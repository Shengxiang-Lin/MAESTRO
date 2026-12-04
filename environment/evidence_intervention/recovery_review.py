"""Review an actual post-recovery decision without inventing a clean pair.

This bounded candidate builder uses the existing report and Main reviewers,
and emits native O1 prompt/action plus deterministic Thinking. It does not
modify the original accepted single-turn case or publish training rows.
"""
from __future__ import annotations

from copy import deepcopy

from environment.supervision.thinking.constructor import construct
from environment.trajectory_synthesis.main.action.author import author_delegate_action, author_complete_action
from environment.trajectory_synthesis.main.action.validation import action_issues
from environment.trajectory_synthesis.main.action.assignment import proposed_template_action
from environment.trajectory_synthesis.main.action.validation import completion_issues
from environment.trajectory_synthesis.main.prompt_renderer import o1_history, o1_prompt
from .decision_reward_replay import replay_decision_context
from .inspection.goal_assessment import completion_template
from .inspection.joint_evidence import public_rows
from .inspection.publication_guard import review_turn_surface
from .inspection.visible_claim_state import audit_visible_claim_states
from .inspection.visible_history import visible_history_reasoning_issues
from .orchestration.action_binding import bind_tasks
from .orchestration.main_decision_contract import (
    build_main_decision_contract, critic_denies_confirmed_conflict,
)
from .orchestration.reasoning_fidelity import (
    reasoning_evidence_issues, reasoning_action_issues, reasoning_source_attribution_issues,
)
from .recovery_continuation import execute_received_batch, alternative_recheck_batches
from .reporting.author import naturalize_report
from .reporting.surface import sanitize_public_report, delivered_records
from .runtime.evidence_planning import plan_evidence_batch
from .runtime.faults import relation_rows
from .trajectory_builder import (
    source_catalog, _history_batch, _as_public,
    _MAIN_DECISION_AUTHOR_SYSTEM, _MAIN_REASONING_CRITIC_SYSTEM,
)


def _reviewed_report(task, attempt, *, instruction, model_alias, author, critic, max_revisions):
    # Force the existing cited-record contract for this new attempt so
    # semantic fidelity can be independently rechecked from the public Result.
    report, status = naturalize_report(
        task, attempt, instruction=instruction, model_alias=model_alias,
        reviewed={"result_encoding": "typed_evidence_json_v1"},
        author=author, critic=critic, max_revisions=max_revisions,
    )
    if (status.get("status") != "accepted" or status.get("mode") != "llm_reviewed"
            or not status.get("actual_workproduct_immutable")):
        raise ValueError("continuation_feedback_not_reviewed")
    report = _as_public(sanitize_public_report(report))
    validate_recovery_delivery(task, attempt, report, instruction=instruction, model_alias=model_alias)
    return report, status


def validate_recovery_delivery(task, attempt, report, *, instruction, model_alias):
    """Recheck exact public delivery against a new execution, without model calls."""
    if report.get("task_instruction") != instruction or report.get("model") != model_alias:
        raise ValueError("continuation_feedback_assignment_drift")
    if attempt.status == "missing":
        if report.get("finish_result") is not None:
            raise ValueError("continuation_missing_feedback_drift")
    else:
        finish = report.get("finish_result") or {}
        expected = relation_rows(attempt.product)
        if (finish.get("status") != attempt.status
                or delivered_records(finish.get("result") or "") != expected
                or public_rows(report, task["outputs"]["typed_relation"])
                   != [row["values"] for row in expected]):
            raise ValueError("continuation_feedback_value_drift")


def review_recovery_continuation(scene, episode, audit, *, parent_case_id,
                                 author, critic, report_author, report_critic,
                                 sub_model, max_rounds=16, max_cost=80,
                                 max_revisions=2, alternate_index=None, repeat_missing=False):
    """Review one actual retry or a legal alternate source recheck.

    An alternate branch begins with a separately compiled legal action;
    its initial action is a private simulator intervention, not a reviewed
    training target. Only the subsequent reviewed decision is a candidate.
    """
    if any(client is None for client in (author, critic, report_author, report_critic)):
        raise ValueError("continuation_requires_all_review_clients")
    settings = dict(audit["decision_reward_settings"])
    state, snapshot = replay_decision_context(scene, episode, audit, **settings)
    rnd = episode["branch_round"]
    last = episode["trajectory"][-1]
    base = {"schema": "maestro.reviewed_recovery_candidate", "private_only": True,
            "release_policy": "reviewed_candidate_not_auto_promoted",
            "parent_case_id": parent_case_id, "scene_id": scene["task_id"],
            "decision_round": rnd + 1}
    def reject(reason, **extra):
        return {**base, "status": "rejected", "reason": reason, **extra}
    if last["action"] != "delegate_task" or not snapshot["scorable"] or rnd >= max_rounds:
        return reject("not_recovery_or_round_budget")
    chosen = audit["decision_audit"][0]["task_ids"]
    binding = bind_tasks(last["params"]["tasks"], snapshot)
    if (not binding["valid"] or binding["task_ids"] != chosen
            or not any(opt["kind"] == "repair" for opt in binding["selected"])):
        return reject("pending_action_not_bound_recovery")
    executed_action = {key: deepcopy(last[key]) for key in ("action", "reasoning", "params")}
    branch = "reference"
    if repeat_missing and alternate_index is not None:
        return reject("conflicting_continuation_interventions")
    if repeat_missing:
        branch = "missing_retry"
    if alternate_index is not None:
        alternatives = alternative_recheck_batches(state, snapshot, chosen)
        if type(alternate_index) is not int or not 0 <= alternate_index < len(alternatives):
            return reject("alternative_not_admissible")
        chosen = alternatives[alternate_index]
        _, assignments = plan_evidence_batch(
            state, chosen, round_number=rnd, repairs=chosen,
            catalog=source_catalog(scene), model_alias=settings["model_alias"])
        for item in assignments:
            item.pop("grouped_request_ids")
        executed_action = proposed_template_action(assignments)
        branch = "alternate_recheck_" + str(alternate_index + 1)
        alternative_binding = bind_tasks(executed_action["params"]["tasks"], snapshot)
        if not alternative_binding["valid"] or alternative_binding["task_ids"] != chosen:
            return reject("alternate_action_binding_failed")
    base["branch"] = branch
    failed_tid = next((tid for tid in chosen if any(
        opt["task_id"] == tid and opt["kind"] == "repair" for opt in snapshot["actionable"])), None) if repeat_missing else None
    reviews = []
    def render(task, attempt, *, instruction, model_alias):
        report, status = _reviewed_report(
            task, attempt, instruction=instruction, model_alias=model_alias,
            author=report_author, critic=report_critic, max_revisions=max_revisions)
        reviews.append(status)
        return report

    try:
        received, execution = execute_received_batch(
            state, chosen, executed_action["params"]["tasks"], rnd=rnd,
            settings=settings, max_cost=max_cost, report_renderer=render,
            repeat_missing=failed_tid)
    except ValueError as exc:
        return reject(str(exc), report_reviews=reviews)
    if received is None:
        return reject(execution["status"], report_reviews=reviews)
    contract = execution["next"]
    if contract.get("action") is None:
        return reject(contract["status"], report_reviews=reviews)
    reward = contract["reward_state"]
    if reward.get("scorable") is not True:
        return reject("continuation_next_state_unscorable", report_reviews=reviews)
    # Re-render the exact received prefix plus the NEW reviewed batch.
    # The old pending action had no result and must not appear twice.
    trajectory = deepcopy(episode["trajectory"][:-1])
    trajectory.append({
        "attempt": rnd, **executed_action,
        "result": {"subtask_results": execution["returned"],
                   "total_subtasks": len(execution["returned"]),
                   "all_done": all((r.get("finish_result") or {}).get("status") == "done"
                                   for r in execution["returned"])},
    })
    entries = [_history_batch(step["attempt"], step["result"]["subtask_results"])
               for step in trajectory]
    history = o1_history(entries)
    prompt = o1_prompt(scene, entries, attempt=rnd + 1, max_attempts=max_rounds,
                       sub_model=sub_model, model_alias=settings["model_alias"])
    if contract["action"]["action"] == "delegate_task":
        batch = contract["next_task_ids"]
        requests, assignments = plan_evidence_batch(
            received, batch, round_number=rnd + 1, repairs=contract["remaining_repairs"],
            catalog=source_catalog(scene), model_alias=settings["model_alias"])
        for item in assignments:
            item.pop("grouped_request_ids")
        if proposed_template_action(assignments)["params"] != contract["action"]["params"]:
            return reject("continuation_dispatch_rebuild_drift", report_reviews=reviews)
        goals = [{k: req.get(k) for k in ("operation", "target_fields", "verification_focus",
                                         "main_visible_justification")} for req in requests]
        decision_contract = build_main_decision_contract(entries, goals, number_of_tasks=len(batch))
        def guard(reason):
            return (reasoning_evidence_issues(reason, goals)
                    + reasoning_action_issues(reason, assignments, question=scene["question"],
                                              visible_text=prompt)
                    + visible_history_reasoning_issues(reason, decision_contract["prior_field_activity"])
                    + reasoning_source_attribution_issues(reason, entries))
        action, status = author_delegate_action(
            assignments=assignments, prompt=prompt, author=author, critic=critic,
            max_revisions=max_revisions, freeze_assignment_prose=True,
            author_system=_MAIN_DECISION_AUTHOR_SYSTEM, critic_system=_MAIN_REASONING_CRITIC_SYSTEM,
            reasoning_goals=goals, decision_contract=decision_contract,
            reasoning_guard=guard,
            critic_conflict_objection=lambda review: critic_denies_confirmed_conflict(review, decision_contract))
        if action is not None:
            bound = bind_tasks(action["params"]["tasks"], reward)
            if (action_issues(action, assignments, prompt=prompt)
                    or guard(action["reasoning"]) or not bound["valid"]
                    or bound["task_ids"] != batch
                    or action["params"] != contract["action"]["params"]):
                return reject("continuation_main_dispatch_drift", report_reviews=reviews)
    else:
        proof = reward.get("goal_assessment")
        if proof:
            from environment.evidence_semantics.materialized_support import completion_reports
            delivered = completion_reports(proof, received.public_reports)
            template = completion_template(proof, delivered)
        else:
            tid = scene["macro_graph"]["terminal_task_id"]
            delivered = {tid: received.public_reports[tid]}
            quote = delivered[tid]["finish_result"]["result"].strip().replace("\n", " ")[:360].rstrip()
            template = {"action": "complete",
                        "reasoning": 'The returned result supports the requested answer. Evidence: "' + quote + '".',
                        "params": deepcopy(contract["action"]["params"])}
        action, status = author_complete_action(
            template=template, prompt=prompt, delivered=delivered,
            author=author, critic=critic, max_revisions=max_revisions)
        if action is not None and completion_issues(
                action, expected_answer=reward["expected_completion_answer"], delivered=delivered):
            return reject("continuation_completion_drift", report_reviews=reviews)
    if (action is None or status.get("status") != "accepted"
            or not status.get("mode", "").startswith("llm_reviewed_")):
        return reject("continuation_main_not_reviewed", report_reviews=reviews, main_review=status)
    turn = {"input": {"subtask_history": history}, "output": action}
    if review_turn_surface(turn):
        return reject("continuation_publication_guard", report_reviews=reviews, main_review=status)
    case_id = parent_case_id + ":recovery:" + branch
    decision_id = case_id + f":round:{rnd + 1:02d}"
    bindings = {step["attempt"]: scene["macro_graph"]["reference_waves"][step["attempt"] - 1]
                for step in trajectory[:-1]}
    bindings[rnd] = chosen
    claim_audit = audit_visible_claim_states(scene, trajectory, task_ids_by_round=bindings)
    claims = {**claim_audit["rounds"][-1], "task_id": scene["task_id"],
              "round_sample_id": case_id}
    row = {"decision_id": decision_id, "scene_id": scene["task_id"], "case_id": case_id,
           "source": "untrusted", "state_type": "recovery_continuation",
           "decision_round": rnd + 1, "prompt": [{"role": "user", "content": prompt}],
           "reference_action": action, "eligible_by_deterministic_checks": True}
    label = {k: deepcopy(row[k]) for k in ("decision_id", "scene_id", "case_id", "reference_action")}
    label["reward_state"] = reward
    thinking = construct(row, label, claims, scene=scene)
    return {**base, "status": "reviewed", "decision_id": decision_id,
            "decision": row, "label": label, "claim_snapshot": claims,
            "thinking": thinking, "report_reviews": reviews, "main_review": status,
            "executed_history": trajectory,
            "executed_task_ids": chosen,
            "continuation_status": contract["status"]}
