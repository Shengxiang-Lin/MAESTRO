"""Review Untrusted execution reports before reviewing Main actions.

Evidence simulation freezes requests, actual Attempt traces and batch ordering.
Report review changes only language. Main authoring uses finalized public
history and prior actions, never private Attempt data or Gold as evidence.
Evidence-bound assignments keep their scope and tools while using the final
public context.
"""
from __future__ import annotations

from environment.evidence_semantics.completion_contract import public_completion_contract
from environment.evidence_semantics.policy import SEMANTICS_VERSION

from copy import deepcopy
from hashlib import sha256
import json

from environment.trajectory_synthesis.main.action_author import (
    _assignment, action_issues, proposed_template_action,
    author_delegate_action, author_complete_action,
)
from environment.trajectory_synthesis.main.prompt_renderer import (
    o1_prompt, o1_history, source_catalog,
)
from environment.trajectory_synthesis.main.trajectory_builder import _strict_reports
from environment.task_construction.execution.program_ir import Relation
from .reporting.author import naturalize_report
from .reporting.surface import sanitize_public_report
from environment.evidence_intervention.orchestration.reasoning_fidelity import (
    reasoning_evidence_issues, reasoning_action_issues,
    reasoning_source_attribution_issues,
)
from environment.evidence_intervention.inspection.visible_history import visible_history_reasoning_issues
from environment.evidence_intervention.orchestration.main_decision_contract import (
    build_main_decision_contract, critic_denies_confirmed_conflict,
)
from environment.decision_supervision import (
    author_context as task_aware_author_context, task_progress,
    uses_task_aware_supervision,
)
from .state_machine import Attempt
from .inspection.goal_assessment import completion_template
from environment.trajectory_synthesis.main.action_validation import completion_issues
from .runtime.evidence_planning import evidence_handoff_context
from environment.evidence_intervention.inspection.visible_claim_state import audit_visible_claim_states
from .trajectory_builder import (
    _MAIN_DECISION_AUTHOR_SYSTEM, _MAIN_REASONING_CRITIC_SYSTEM, _history_batch,
    _as_public,
)


def _attempt_from_audit(task: dict, entry: dict) -> Attempt:
    runtime = entry["runtime"]
    # A previously executed attempt can become 'stale' or 'disputed' later.
    # Report the original delivery outcome rather than the *later* plan state.
    status = runtime.get("status", entry["status"])
    rows = entry["rows"]
    relation = None if status == "missing" else Relation(
        tuple(task["outputs"]["typed_relation"]), tuple({
            "values": deepcopy(row["values"]),
            "support": tuple(row["source_fact_refs"]),
        } for row in rows),
    )
    return Attempt(
        task_id=task["task_id"], version=entry["version"], status=status,
        product=relation,
        available_fields=tuple(runtime.get("available_fields", [])),
        used_parent_versions=entry["used_parent_versions"],
        runtime=deepcopy(runtime), cost=entry["cost"],
    )


def _refresh_visible_claim_supervision(
    scene: dict, episode: dict, audit: dict, *,
    observed_rounds: set[int] | None = None,
) -> None:
    """Recompute teacher-only evidence state from FINAL Main-visible reports.

    4A's preliminary text and 4B's finalized Sub-Agent prose are NOT
    interchangeable. When 4C stops at an invalid Main turn, only reports
    received before that failure may contribute to the diagnostic state.
    """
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


def author_branch_reports(scene: dict, trusted_reports: list[dict],
                          episode: dict, audit: dict, *,
                          author=None, critic=None, max_revisions: int = 2,
                          on_report=None, resume_reports=None,
                          on_report_checkpoint=None) -> tuple[dict, dict]:
    """4B authors *only* actual previously simulated Attempt returns.

    The original trusted prefix reports are reused verbatim. 4B does not
    schedule tasks, invoke Main, or redo the underlying poisoned program.
    """
    episode, audit = deepcopy(episode), deepcopy(audit)
    # Untrusted changes the latest delivered report and may expose an
    # already-executed older record; it never adds a hidden verifier task.
    reviewed = _strict_reports(scene, trusted_reports)
    tasks = {t["task_id"]: t for t in scene["macro_graph"]["tasks"]}
    versions = audit["runtime"]["attempt_versions"]
    decision_ids = {
        d["round"]: d["task_ids"]
        for d in audit["decision_audit"] if d.get("decision_kind") == "delegate"
    }
    waves = scene["macro_graph"]["reference_waves"]
    fork = audit["branch_round"]
    review_rows = []
    saved_reports = list(resume_reports or [])
    if len(saved_reports) > len(audit["subagent_report_reviews"]):
        raise ValueError("untrusted_feedback_checkpoint_exceeds_report_count")
    for index, scheduled in enumerate(audit["subagent_report_reviews"]):
        tid, version, round_number = (
            scheduled["task_id"], scheduled["attempt_version"],
            scheduled["round"],
        )
        wave = (waves[round_number - 1] if round_number < fork
                else decision_ids[round_number])
        slot = wave.index(tid)
        step = next(
            x for x in episode["trajectory"]
            if x["action"] == "delegate_task" and x["attempt"] == round_number
        )
        old = step["result"]["subtask_results"][slot]
        record = next(
            v for v in versions[tid] if v["version"] == version
        )
        actual = _attempt_from_audit(tasks[tid], record)
        if index < len(saved_reports):
            cached = saved_reports[index]
            if (cached.get("ordinal") != index + 1
                    or cached.get("task_id") != tid
                    or cached.get("attempt_version") != version
                    or cached.get("round") != round_number
                    or cached.get("task_instruction") != old["task_instruction"]
                    or cached.get("model") != old["model"]):
                raise ValueError("untrusted_feedback_checkpoint_report_alignment_changed")
            report = deepcopy(cached["report"])
            status = deepcopy(cached["authoring"])
        else:
            report, status = naturalize_report(
                tasks[tid], actual,
                instruction=old["task_instruction"], model_alias=old["model"],
                reviewed=reviewed.get(tid), author=author, critic=critic,
                max_revisions=max_revisions,
            )
            if on_report_checkpoint is not None:
                on_report_checkpoint({
                    "ordinal": index + 1,
                    "task_id": tid,
                    "attempt_version": version,
                    "round": round_number,
                    "task_instruction": old["task_instruction"],
                    "model": old["model"],
                    "report": deepcopy(report),
                    "authoring": deepcopy(status),
                })
        report["subtask_index"] = slot
        step["result"]["subtask_results"][slot] = _as_public(
            sanitize_public_report(report)
        )
        review_rows.append({
            **scheduled, "authoring": deepcopy(status),
        })
        if round_number == fork - 1:
            for fault in audit["faults"]:
                if fault["task_id"] == tid:
                    fault["report_mode"] = deepcopy(status)
        if on_report is not None:
            on_report(status)
    audit["subagent_report_reviews"] = review_rows
    _refresh_visible_claim_supervision(scene, episode, audit)
    return episode, audit


def _public_done_null_fields(entries: list[dict]) -> set[str]:
    """Inspect the real O1 *structured* history, not its formatted prose.

    _history_batch/public_history_item flattens finish_result into top-level
    status/result/summary; the O1 prompt formatter does not produce JSON.
    This check uses exactly the report values already delivered to Main.
    """
    from environment.evidence_intervention.orchestration.main_decision_contract import _visible_finish
    missing = set()
    for batch in entries:
        for report in batch.get("subtask_results", []):
            if not isinstance(report, dict):
                continue
            finish = _visible_finish(report)
            if not isinstance(finish, dict) or finish.get("status") != "done":
                continue
            try:
                from .reporting.surface import delivered_records
                rows = delivered_records(finish.get("result", ""))
            except (ValueError, TypeError):
                continue
            if not isinstance(rows, list) or not rows:
                continue
            records = [
                item.get("values", item) for item in rows
                if isinstance(item, dict)
            ]
            if not records or not all(isinstance(row, dict)
                                      for row in records):
                continue
            for field in set().union(*(set(row) for row in records)):
                if all(row.get(field) is None for row in records):
                    missing.add(field)
    return missing


def _visibility_issues(
    requests: list[dict], entries: list[dict], public_history: str,
) -> list[str]:
    """Validate evidence needs against Main's actually received history."""
    visible = public_history.casefold()
    delivered_null_fields = _public_done_null_fields(entries)
    missing = []
    confirmed_report_conflicts = None
    for request in requests:
        for identifier in request.get("known_identifiers", []):
            if identifier.casefold() not in visible:
                missing.append(request["request_id"] + ":" + identifier)
        if request["operation"] in {
            "retry_missing_evidence", "complete_partial_evidence",
        }:
            if (not any(x in visible for x in (
                "missing", "partial", "no result", "unresolved",
                "not delivered", "incomplete", "did not return",
                "did not produce",
            )) and not set(request.get("target_fields") or [])
                            & delivered_null_fields):
                missing.append(request["request_id"] + ":missing_status")
        if request["operation"] == "verify_conflicting_evidence":
            verification_focus = request.get("verification_focus") or {}
            if verification_focus.get("basis") in {
                "result_summary_disagreement", "intra_result_conflict",
            }:
                if confirmed_report_conflicts is None:
                    from .inspection.claim_comparison import public_report_conflicts
                    confirmed_report_conflicts = [
                        {**finding, "observed_round": batch.get("attempt")}
                        for batch in entries
                        for report in batch.get("subtask_results", [])
                        if isinstance(report, dict)
                        for finding in public_report_conflicts(report)
                    ]
                if not any(
                    finding["kind"] == verification_focus["basis"]
                    and finding["field"] == verification_focus.get("attribute")
                    and finding["subject"] == verification_focus.get("subject")
                    and (verification_focus.get("observed_round") is None
                         or finding["observed_round"] ==
                         verification_focus["observed_round"])
                    for finding in confirmed_report_conflicts
                ):
                    missing.append(request["request_id"] + ":unseen_verification_focus")
            from environment.evidence_intervention.runtime.evidence_planning import _IDENT
            for identifier in _IDENT.findall(
                request["main_visible_justification"]
            ):
                if identifier.casefold() not in visible:
                    missing.append(
                        request["request_id"] + ":unseen_conflict:" + identifier
                    )
    return missing


def _validate_evidence_dispatch(plan: dict, assignments: list[dict],
                                *, prompt: str) -> None:
    """Code-owned 4A/4B semantic and source contract, BEFORE Main authoring.

    The LLM must not be tasked with deciding whether a frozen Macro
    operator/route is valid. It can only explain a validated decision.
    """
    requests = {
        item["request_id"]: item for item in plan["evidence_requests"]
    }
    dispatches = plan["dispatch"]
    if (not dispatches or len(dispatches) != len(assignments)
            or len({x["execution_binding"]["macro_task_id"]
                    for x in dispatches}) != len(dispatches)):
        raise ValueError("untrusted_main_dispatch_cardinality_or_binding_invalid")
    covered = []
    for i, (dispatch, assignment) in enumerate(zip(dispatches, assignments)):
        contracted = dispatch["assignment_contract"]
        req_ids = dispatch["evidence_request_ids"]
        if not req_ids or any(x not in requests for x in req_ids):
            raise ValueError("untrusted_main_dispatch_unresolved_request")
        covered.extend(req_ids)
        if any(assignment[k] != contracted[k] for k in (
            "model", "tools", "source_ids", "output_fields",
            "focus_fields", "needs_upstream"
        )):
            raise ValueError("untrusted_main_dispatch_source_or_schema_changed")
        instruction = assignment["target_instruction"].casefold()
        for rid in req_ids:
            for field in requests[rid]["target_fields"]:
                if (field.casefold() not in instruction
                        and field.replace("_", " ").casefold()
                            not in instruction):
                    raise ValueError(
                        f"untrusted_main_dispatch_missing_requested_field:{i}:{field}"
                    )
        if not all(
            sid in assignment["target_instruction"] + assignment["context"]
            for sid in contracted["source_ids"]
        ):
            raise ValueError("untrusted_main_dispatch_source_not_named")
    if len(covered) != len(set(covered)) or set(covered) != set(requests):
        raise ValueError("untrusted_main_dispatch_not_exact_cover")
    issues = action_issues(
        proposed_template_action(assignments), assignments, prompt=prompt,
    )
    if issues:
        raise ValueError(
            "untrusted_main_dispatch_o1_contract_invalid:" + ",".join(issues)
        )


def _replay_final_witness(scene, episode, audit, *, selected_realization, model_alias):
    """One private replay implementation for pre-review and publication."""
    from .decision_reward_replay import replay_reward_states
    from .scenario.single_turn_selection import (
        current_public_witness, admissible_realization, joint_accessibility,
    )
    from .scenario.observable_scenarios import classify_observable_scenario
    settings = audit.get("decision_reward_settings") or {}
    fork = audit["branch_round"]
    witness = {"fault_events_applied": audit.get("fault_events_applied", [])}
    states = replay_reward_states(
        scene, episode, audit,
        max_parallel_tasks=settings.get("max_parallel_tasks", 4),
        max_retries=settings.get("max_retries", 1),
        model_alias=settings.get("model_alias", model_alias),
        witness_audit=witness,
    )
    original_states = audit.get("decision_reward_states") or []
    if len(original_states) == len(states) == 1 and (
            original_states[0].get("goal_impact", []) != states[0].get("goal_impact", [])):
        raise ValueError("reviewed_goal_impact_changed")
    issues, conflicts = current_public_witness(witness, fork)
    realized = classify_observable_scenario(issues, conflicts)
    accessibility = joint_accessibility(
        issues, episode, scene["macro_graph"]["reference_waves"][fork - 2], fork,
    )
    if (not admissible_realization(realized)
            or realized["scenario_id"] != selected_realization["scenario_id"]
            or (realized["scenario_id"] == "II3" and any(
                row["accessibility"] == "report_local" for row in accessibility))):
        raise ValueError("reviewed_report_lost_target_public_witness")
    if uses_task_aware_supervision(scene):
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
    from .decision_reward_replay import replay_reward_states
    from .scenario.single_turn_selection import current_public_witness, admissible_realization
    from .scenario.observable_scenarios import classify_observable_scenario
    settings = audit.get("decision_reward_settings") or {}
    witness = {"fault_events_applied": audit.get("fault_events_applied", [])}
    states = replay_reward_states(
        scene, episode, audit,
        max_parallel_tasks=settings.get("max_parallel_tasks", 4),
        max_retries=settings.get("max_retries", 1),
        model_alias=settings.get("model_alias", model_alias), witness_audit=witness)
    issues, conflicts = current_public_witness(witness, audit["branch_round"])
    realized = classify_observable_scenario(issues, conflicts)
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


def _restore_main_checkpoint(saved_actions, *, ordinal, round_number, kind, prompt_sha256):
    """Read the reviewed action/status for the exact current public prompt."""
    if ordinal > len(saved_actions):
        return None
    cached = saved_actions[ordinal - 1]
    if cached is None:
        return None
    if (cached.get("ordinal") != ordinal
            or cached.get("round") != round_number
            or cached.get("kind") != kind
            or cached.get("prompt_sha256") != prompt_sha256):
        failure = "dispatch" if kind == "delegate" else "completion"
        raise ValueError(f"untrusted_main_checkpoint_{failure}_drift")
    return deepcopy(cached["action"]), deepcopy(cached["authoring"])


def author_branch_main(scene: dict, episode: dict, audit: dict, *,
                       author=None, critic=None,
                       max_revisions: int = 2,
                       max_rounds: int = 16,
                       sub_model: str = "qwen3-8b",
                       model_alias: str = "model_1",
                       on_main=None, resume_actions=None,
                       on_main_checkpoint=None) -> tuple[dict, list[dict], dict]:
    """4C writes all Main turns after 4B has completed, from public history."""
    episode, audit = deepcopy(episode), deepcopy(audit)
    # Trusted Main prefix reports may still contain synthetic Macro /
    # primitive IDs. Normalize their public PROSE before building either
    # Main's O1 prompt or the emitted SFT subtask_history. Never alter the
    # underlying WorkProduct / source provenance in the private ledger.
    for visible_step in episode["trajectory"]:
        if visible_step.get("action") != "delegate_task":
            continue
        report_list = (visible_step.get("result") or {}).get(
            "subtask_results", []
        )
        visible_step["result"]["subtask_results"] = [
            sanitize_public_report(report) for report in report_list
        ]
    fork = audit["branch_round"]
    from .scenario.single_turn_selection import current_public_witness
    from .scenario.observable_scenarios import classify_observable_scenario
    # Lock the actual fault simulation classification, not its construction hint.
    initial_issues, initial_conflicts = current_public_witness(audit, fork)
    selected_realization = classify_observable_scenario(initial_issues, initial_conflicts)
    if episode.get("decision_semantics_version") == SEMANTICS_VERSION:
        try:
            audit = refresh_received_decision(scene, episode, audit, model_alias=model_alias)
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            audit.update(outcome="language_review_unaccepted", language_review_accepted=False,
                         accepted_turns=0, decision_reward_replay_error=str(exc)[:300])
            audit["language_evidence_issues"] = ["final_report_context_not_supported"]
            return episode, [], audit
        selected_realization = audit["selected_realization"]
    audit["selected_realization"] = selected_realization
    plans = {p["round"]: p for p in audit.get("evidence_plan", [])}
    tasks = {t["task_id"]: t for t in scene["macro_graph"]["tasks"]}
    catalog = source_catalog(scene)
    entries, latest, turns, reviews = [], {}, [], []
    saved_actions = list(resume_actions or [])
    expected_actions = sum(
        step["attempt"] >= fork and step["action"] in {
            "delegate_task", "complete",
        } for step in episode["trajectory"]
    )
    if len(saved_actions) > expected_actions:
        raise ValueError("untrusted_main_checkpoint_exceeds_decision_count")
    failure = None
    for step in episode["trajectory"]:
        round_number = step["attempt"]
        if round_number >= fork and step["action"] in {
            "delegate_task", "complete",
        }:
            prompt = o1_prompt(
                scene, entries, attempt=round_number,
                max_attempts=max_rounds, sub_model=sub_model,
                model_alias=model_alias,
            )
            kind = "delegate" if step["action"] == "delegate_task" else "complete"
            ordinal = len(reviews) + 1
            prompt_sha256 = sha256(prompt.encode("utf-8")).hexdigest()
            if step["action"] == "delegate_task":
                if (uses_task_aware_supervision(scene)
                        and audit.get("execution_outcome") == "single_turn_planned"):
                    try:
                        pre_states, _, _ = _replay_final_witness(
                            scene, episode, audit, selected_realization=selected_realization,
                            model_alias=model_alias,
                        )
                    except (ValueError, KeyError, TypeError) as exc:
                        failure = "untrusted_main_evidence_not_main_visible:final_replay"
                        audit["decision_reward_replay_error"] = str(exc)[:300]
                        break
                else:
                    pre_states = []
                plan = plans[round_number]
                history = json.dumps(entries, ensure_ascii=False)
                issues = _visibility_issues(plan["evidence_requests"], entries, history)
                if issues:
                    failure = "untrusted_main_evidence_not_main_visible:" + ",".join(issues)
                    break
                assignments = []
                for dispatch in plan["dispatch"]:
                    tid = dispatch["execution_binding"]["macro_task_id"]
                    planned = dispatch["assignment_contract"]
                    # The fixed semantics and tool scope come from 4A.
                    # Untrusted feedback review's actual report language supplies up-to-date
                    # parent context; never copy future or private records.
                    modern = uses_task_aware_supervision(scene)
                    current = _assignment(
                        tasks[tid], catalog, latest, model_alias=model_alias,
                        compile_contract=modern,
                    )
                    if modern:
                        current["context"] = evidence_handoff_context(tasks[tid], latest)
                    current["target_instruction"] = planned["target_instruction"]
                    current["focus_fields"] = list(planned["focus_fields"])
                    if "instruction_limit" in planned:
                        current["instruction_limit"] = planned["instruction_limit"]
                    current_request = next(
                        req for req in plan["evidence_requests"]
                        if req["request_id"] in dispatch["evidence_request_ids"]
                    )
                    verification_focus = current_request.get("verification_focus")
                    focus_context = (
                        " Public verification focus: "
                        + verification_focus["attribute"] + " for "
                        + verification_focus["subject"] + "."
                        if verification_focus else ""
                    )
                    context = (
                        current["context"] + focus_context
                        + " Current evidence need: "
                        + current_request["main_visible_justification"]
                    )
                    current["context"] = context if modern else context[:3500]
                    assignments.append(current)
                try:
                    _validate_evidence_dispatch(
                        plan, assignments, prompt=prompt,
                    )
                except ValueError as exc:
                    # Keep the *entire* preceding 4B language audit and
                    # prior 4C reviewed decisions. This is a publication
                    # failure, not a new execution failure or a reason to
                    # erase the successfully replayed 4A evidence.
                    failure = (
                        "untrusted_main_dispatch_validation_rejected:" + str(exc)
                    )
                    break
                # Both Author and Critic see the *observable* reason
                # for a pending check, not merely a list of output fields.
                # Without it the Critic can falsely deny a genuine
                # Result/Summary discrepancy in the delivered reports.
                visible_goals = [{
                    "operation": req["operation"],
                    "target_fields": list(req["target_fields"]),
                    "verification_focus": req.get("verification_focus"),
                    "main_visible_justification":
                        req["main_visible_justification"],
                } for req in plan["evidence_requests"]]
                # Compile only the facts Main could read in its current
                # O1 history. A private planner's VERIFY label alone cannot
                # establish a contradiction: Result/Summary must differ in
                # one delivered public Sub-Agent report.
                decision_contract = build_main_decision_contract(
                    entries, visible_goals, number_of_tasks=len(assignments),
                )
                author_prompt = prompt
                if uses_task_aware_supervision(scene):
                    progress = task_progress(
                        scene, latest,
                        [item["execution_binding"]["macro_task_id"]
                         for item in plan["dispatch"]],
                        requests=plan["evidence_requests"],
                    )
                    author_prompt = task_aware_author_context(prompt, progress)
                    decision_contract["task_progress"] = progress
                    if pre_states:
                        selected = {item["execution_binding"]["macro_task_id"]
                                    for item in plan["dispatch"]}
                        options = pre_states[0]["actionable"]
                        chosen = [item for item in options if item["task_id"] in selected]
                        decision_contract["coordination_guidance"] = {
                            "selected_repair_count": sum(item["kind"] == "repair" for item in chosen),
                            "selected_progress_count": sum(item["kind"] == "new" for item in chosen),
                            "instruction": (
                                "Explain how the observed evidence problem affects a user requirement "
                                "or a dependent lookup. If both a repair and independent progress "
                                "are selected, explain why they can proceed together. "
                                "Do not invent affected tasks or claim a future result."
                            ),
                        }
                author_system = _MAIN_DECISION_AUTHOR_SYSTEM
                if pre_states and pre_states[0].get("goal_impact"):
                    # Only public field names and proved dependency semantics,
                    # never private task IDs or unavailable values.
                    guidance = []
                    for item in pre_states[0]["goal_impact"]:
                        field_names = item.get("missing_fields", [])
                        if item.get("basis") == "public_disjoint_catalog_context":
                            finding = item["contextual_issue"]
                            guidance.append({"observed_issue": {k: finding[k] for k in (
                                "subject", "field", "reported_value", "relation_implied_value")},
                                "required_handoff_fields": item["handoff_fields"]})
                        else:
                            guidance.append({"affected_fields": field_names or
                                             [item.get("disputed_field") or item.get("changed_field")
                                              or (item.get("claim") or {}).get("attribute")],
                                             "required_fields": sorted({f for consumer in item.get("direct_consumers", [])
                                                                         for f in consumer["required_fields"]})})
                    decision_contract["nonblocking_evidence_issues"] = guidance
                    author_system += ("\nRecognize the observed discrepancy and explain why the remaining "
                                      "goal-required handoff is sufficient. Continue the required investigation "
                                      "without unnecessary repair or claiming the anomaly was resolved.\n"
                                      + json.dumps(guidance, ensure_ascii=False))
                if any(goal.get("verification_focus") for goal in visible_goals):
                    author_system += (
                        "\nWhen a request identifies a public verification_focus,"
                        " name its exact disputed attribute and subject in"
                        " the reasoning. The other required output fields"
                        " remain in the same Macro handoff, but are NOT"
                        " additional confirmed contradictions. Do not"
                        " claim either side of the dispute has been proved.\n"
                    )
                if any(goal["operation"] == "derive_from_returned_evidence"
                       for goal in visible_goals):
                    author_system += (
                        "\nThis round performs a pending derivation. Describe how "
                        "the identified entity will be matched against the returned "
                        "records and how the requested comparison or calculation "
                        "will be performed. Keep the explanation focused on that "
                        "pending work. Do not assert that all prerequisites are "
                        "verified or retell older event-validation steps."
                    )
                guard_drafts = []
                def check_reasoning(text):
                    problems = (
                        reasoning_evidence_issues(text, visible_goals)
                        + reasoning_action_issues(
                            text, assignments, question=scene["question"],
                            visible_text=(prompt if uses_task_aware_supervision(scene)
                                          else prompt + " " + json.dumps(
                                              assignments, ensure_ascii=False)),
                        )
                        + visible_history_reasoning_issues(
                            text, decision_contract["prior_field_activity"])
                        + reasoning_source_attribution_issues(text, entries)
                    )
                    if problems:
                        guard_drafts.append({"reasoning": text, "issues": list(problems)})
                    hints = {
                        "unobserved_identifier_in_reasoning":
                            "Copy identifiers exactly from the already received reports "
                            "or omit an unnecessary identifier; do not introduce a new or misspelled key.",
                        "observation_year_lookup_claims_date_coordinate_extraction":
                            "This lookup returns observation identifiers and years for counting. "
                            "Do not say it extracts dates, coordinates or location measurements.",
                        "intermediate_identifier_claimed_as_final_place_name":
                            "The entity_N value is an intermediate relationship identifier. "
                            "Explain its role as the next lookup key, not a final place name.",
                        "intermediate_field_claimed_as_question_output":
                            "Explain that this identifier enables an intermediate lookup. "
                            "Do not say the user explicitly requests this intermediate field.",
                        "date_pair_replaced_with_observation_date_extrema":
                            "Use the named date_a and date_b values. Observation-log years "
                            "are for the observation count, not the date-pair calculation.",
                        "source_free_action_claims_external_acquisition":
                            "Explain recomputation from already returned observations; "
                            "the current assignment performs no new external acquisition.",
                    }
                    return [
                        issue + (": " + hints[issue.split(":", 1)[0]]
                                 if issue.split(":", 1)[0] in hints else "")
                        for issue in problems
                    ]
                cached = _restore_main_checkpoint(
                    saved_actions, ordinal=ordinal, round_number=round_number,
                    kind=kind, prompt_sha256=prompt_sha256,
                )
                if cached is not None:
                    action, status = cached
                else:
                    action, status = author_delegate_action(
                        assignments=assignments, prompt=author_prompt,
                        validation_prompt=prompt,
                        author=author, critic=critic,
                        max_revisions=max_revisions,
                        author_system=author_system,
                        critic_system=_MAIN_REASONING_CRITIC_SYSTEM,
                        freeze_assignment_prose=True,
                        reasoning_goals=visible_goals,
                        decision_contract=decision_contract,
                        critic_conflict_objection=(
                            lambda review: critic_denies_confirmed_conflict(
                                review, decision_contract,
                            )
                        ),
                        reasoning_guard=check_reasoning if author is not None else None,
                    )
                    if guard_drafts:
                        status["reasoning_guard_drafts"] = guard_drafts
                # The final Main instruction/context must be exactly the
                # field-and-source-scoped 4A contract rebuilt against FINAL
                # 4B evidence, even if a fluent LLM drafted an unrelated
                # task objective. Never mutate the contract to fit the LLM.
                if action is not None and action.get("params") != (
                    proposed_template_action(assignments)["params"]
                ):
                    raise ValueError(
                        "untrusted_main_evidence_assignment_semantic_drift"
                    )
            else:
                # Rebuild the proof from the FINAL reports before authoring
                # or restoring a completion. Never cite the disputed output
                # as sufficient evidence or copy a hidden answer into a label.
                try:
                    pre_states, _, _ = _replay_final_witness(
                        scene, episode, audit, selected_realization=selected_realization,
                        model_alias=model_alias,
                    )
                    goal = pre_states[0]["goal_assessment"]
                    from environment.evidence_semantics.materialized_support import completion_reports
                    delivered = completion_reports(goal, latest)
                    expected = completion_template(goal, delivered)
                except (ValueError, KeyError, TypeError, IndexError) as exc:
                    failure = "untrusted_main_evidence_not_main_visible:completion_replay"
                    audit["decision_reward_replay_error"] = str(exc)[:300]
                    break
                cached = _restore_main_checkpoint(
                    saved_actions, ordinal=ordinal, round_number=round_number,
                    kind=kind, prompt_sha256=prompt_sha256,
                )
                if cached is not None:
                    action, status = cached
                else:
                    action, status = author_complete_action(
                        template=expected, prompt=prompt,
                        delivered=delivered,
                        author=author, critic=critic,
                        max_revisions=max_revisions,
                        public_derivation=(public_completion_contract(goal)
                            if goal.get('semantics_version') == SEMANTICS_VERSION else None),
                    )
                if action is not None and completion_issues(
                        action, expected_answer=goal["derived_answer"], delivered=delivered):
                    failure = "untrusted_main_completion_validation_rejected"
                    break
            if cached is None and on_main_checkpoint is not None:
                on_main_checkpoint({
                    "ordinal": ordinal,
                    "round": round_number,
                    "kind": kind,
                    "prompt_sha256": prompt_sha256,
                    "action": deepcopy(action),
                    "authoring": deepcopy(status),
                })
            reviews.append({
                "round": round_number,
                "kind": kind,
                "authoring": deepcopy(status),
            })
            if on_main is not None:
                on_main(status)
            if action is None:
                failure = "main_action_not_accepted"
                break
            step["reasoning"] = action["reasoning"]
            step["params"] = deepcopy(action["params"])
            if step["action"] == "delegate_task":
                # In this offline pipeline 4B was authored before 4C.
                # Rebind only the public *instruction metadata* to the
                # final Main-assigned language. Actual observed evidence,
                # report prose and frozen WorkProduct are unchanged.
                for report, task_action in zip(
                    step["result"]["subtask_results"],
                    action["params"]["tasks"],
                ):
                    report["task_instruction"] = task_action[
                        "task_instruction"
                    ]
                    report["model"] = task_action["model"]
            prefix = (
                (audit.get("event_scenario") or {}).get("scenario_id") or ""
            )
            sample_id = (
                prefix + f"-round-{round_number:02d}"
                if "-candidate-" in prefix else
                scene["task_id"] +
                f"-branch-{fork:02d}-round-{round_number:02d}"
            )
            turns.append({
                "sample_id": sample_id,
                "task_id": scene["task_id"], "round": round_number,
                "input": {
                    "subtask_history": o1_history(entries),
                },
                "output": deepcopy(action),
                "generation_mode": status["mode"],
            })
        if step["action"] == "delegate_task":
            ids = (scene["macro_graph"]["reference_waves"][round_number - 1]
                   if round_number < fork else
                   [d["execution_binding"]["macro_task_id"]
                    for d in plans[round_number]["dispatch"]])
            returned = step["result"]["subtask_results"]
            for tid, report in zip(ids, returned):
                latest[tid] = report
            entries.append(_history_batch(round_number, returned))
    execution_outcome = audit["execution_outcome"]
    had_report_fallback = any(
        row["authoring"].get("mode") == "grounded_template_fallback"
        for row in audit["subagent_report_reviews"]
    )
    had_main_fallback = any(
        row["authoring"].get("mode") ==
        "teacher_grounded_completion_fallback"
        for row in reviews
    )
    if failure is not None:
        outcome = ("language_review_unaccepted"
                   if failure.startswith((
                       "untrusted_main_evidence_not_main_visible",
                       "untrusted_main_dispatch_validation_rejected",
                   ))
                   else failure)
    elif execution_outcome == "single_turn_planned" and (
        had_report_fallback or had_main_fallback
    ):
        outcome = "language_review_unaccepted"
    elif execution_outcome == "single_turn_planned":
        outcome = "single_turn_accepted"
    else:
        outcome = execution_outcome
    # Preserve each individually reviewed Main decision in the PRIVATE
    # per-round audit even when a later report or terminal result invalidates
    # the complete branch. The publisher may review *local* decisions
    # separately, but cannot silently promote them to globally correct reviewed-turn.
    # Use only the reports actually added to Main's O1 history.
    # A failed 4C turn does not grant access to this turn's future
    # simulated Sub-Agent returns, even if 4A/4B precomputed them.
    _refresh_visible_claim_supervision(
        scene, episode, audit,
        observed_rounds={item["attempt"] for item in entries},
    )
    # Stage4B/4C may replace the original 4A report prose. Refresh reward
    # states using the FINAL reports actually delivered to Main; never train
    # on 4A-only snapshots which might disagree with final visible history.
    if outcome == "single_turn_accepted":
        try:
            states, final_witness, accessibility = _replay_final_witness(
                scene, episode, audit, selected_realization=selected_realization,
                model_alias=model_alias,
            )
            audit["decision_reward_states"] = states
            audit["joint_evidence_accessibility"] = accessibility
            audit["observable_issue_snapshots"] = final_witness["observable_issue_snapshots"]
            audit["runtime"]["detected_conflicts"] = final_witness["runtime"]["detected_conflicts"]
            audit["decision_reward_replay_error"] = None
        except (ValueError, KeyError, TypeError) as exc:
            # A one-step positive requires a reproducible FINAL witness.
            audit["decision_reward_states"] = []
            audit["decision_reward_replay_error"] = str(exc)[:300]
            failure = "final_public_witness_or_dispatch_not_reproducible"
            outcome = "main_action_not_accepted"
    audit["candidate_local_turns"] = deepcopy(turns)
    audit["main_action_reviews"] = reviews
    audit["completion_generation_mode"] = next((row["authoring"].get("mode")
                                               for row in reviews if row["kind"] == "complete"), None)
    audit["outcome"] = outcome
    audit["language_review_accepted"] = (
        failure is None and not had_report_fallback and not had_main_fallback
    )
    audit["language_evidence_issues"] = [failure] if failure else []
    audit["accepted_turns"] = (
        len(turns) if outcome == "single_turn_accepted" else 0
    )
    episode["outcome"] = outcome
    return episode, (turns if outcome in {
        "single_turn_accepted"} else []), audit
