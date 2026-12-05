"""Choose independent, visibly actionable Main-turn counterfactuals.

A Trusted Main feedback round can generate many one-fault variants. We keep only
variants whose *current received reports* establish a public problem and for
which the frozen dependency-safe planner has emitted one legal next action.
No future Sub-Agent response or globally successful recovery is required.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Iterable
from hashlib import sha256
import json

from .observable_scenarios import (
    CONSTRUCTION_ORDER, classify_observable_scenario,
)


def _rank(row: dict, seed: int) -> str:
    key = f"{seed}:{row['question_id']}:{row['feedback_round']}:{row['candidate_index']}"
    return sha256(key.encode("utf-8")).hexdigest()



def completion_priority(rows, *, budget, per_round_cap, seed):
    """Reserve bounded review budget for distinct eligible terminal decisions."""
    if budget <= 0:
        return []
    groups=defaultdict(deque)
    for row in sorted(rows,key=lambda r:(
            not any(m != 'unused_value' for m in (r.get('evidence_effect') or {}).get('mechanisms', [])),
            _rank(r,seed))):
        if row.get("candidate_rank") is None or not row.get("action_transition","").startswith("complete->"):
            continue
        groups[(row["question_id"],row["feedback_round"])].append(row)
    keys=sorted(groups,key=lambda k:_rank(groups[k][0],seed))
    chosen=[]
    counts=Counter()
    while len(chosen)<budget and keys:
        next_keys=[]
        for key in keys:
            if len(chosen)>=budget:
                break
            if per_round_cap is not None and counts[key]>=per_round_cap:
                continue
            chosen.append(groups[key].popleft())
            counts[key]+=1
            if groups[key]:
                next_keys.append(key)
        keys=next_keys
    return chosen


def evidence_relation(issues: list[dict], conflicts: list[dict]) -> str:
    """Categorize only an observable, current-feedback evidence relationship.

    Same-source repeated-query inconsistencies are NOT independent evidence.
    An independent claim disagreement needs its own explicit source-origin
    comparison in ExecutionState, never a shared field-name heuristic.
    """
    kinds = {event.get("kind") for event in conflicts}
    if "explicit_independent_claim_disagreement" in kinds:
        return "independent_source_claim_conflict"
    if "cross_round_report_disagreement" in kinds:
        kinds = {event.get("comparison_kind") for event in conflicts}
        if "same_query_result_set" in kinds:
            return "same_source_repeated_query_conflict"
        if "earlier_keyed_handoff" in kinds:
            return "historical_keyed_handoff_conflict"
        return "historical_same_claim_conflict"
    issue_kinds = {issue.get("kind") for issue in issues}
    for kind in (
        "historical_report_conflict", "cross_source_conflict",
        "intra_report_conflict", "entity_association_inconsistency",
        "joint_set_incompatibility", "arithmetic_inconsistency", "lookup_key_disagreement",
        "derived_identifier_disagreement", "done_but_incomplete",
        "partial_delivery", "missing_delivery",
    ):
        if kind in issue_kinds:
            return kind
    return "other_visible_issue" if issues else "no_visible_issue"


def coordination_pattern(evidence_plan: list[dict], *, complete: bool = False) -> tuple[str, tuple[str, ...], int]:
    """Describe a dispatch's actual choices, not a synthetic fault name."""
    if not evidence_plan:
        return ("completion" if complete else "no_dispatch"), (), 0
    current = evidence_plan[-1]
    operations = tuple(sorted({
        item.get("operation", "unknown")
        for item in current.get("evidence_requests", [])
    }))
    dispatch_count = len(current.get("dispatch", []))
    if dispatch_count <= 1:
        return "single_task", operations, dispatch_count
    verification = "verify_conflicting_evidence" in operations
    recovery = any(kind in operations for kind in (
        "retry_missing_evidence", "complete_partial_evidence",
        "refresh_dependent_evidence", "recheck_prior_evidence",
    ))
    advance = any(kind in operations for kind in (
        "retrieve_required_evidence", "derive_from_returned_evidence",
    ))
    if verification and advance:
        label = "verify_and_advance"
    elif recovery and advance:
        label = "repair_and_advance"
    elif verification:
        label = "parallel_verification"
    elif recovery:
        label = "parallel_repair"
    else:
        label = "parallel_independent_progress"
    return label, operations, dispatch_count


def current_public_witness(audit: dict, round_number: int) -> tuple[list, list]:
    """Only reports received just before this Main turn may trigger a sample."""
    latest = round_number - 1
    issues = [
        issue for snap in audit.get("observable_issue_snapshots", [])
        if snap.get("decision_round") == round_number
        for issue in snap.get("issues", [])
        if issue.get("reported_round") == latest or any(
            ref.get("round") == latest for ref in issue.get("report_refs", [])
        )
    ]
    conflicts = [
        event for event in (audit.get("runtime") or {}).get("detected_conflicts", [])
        if event.get("latest_round") == latest
    ]
    # Locality: an incidental problem in a different sibling report cannot
    # make a privately perturbed but publicly indistinguishable report a
    # positive example. Cross-report witnesses may refer to either endpoint.
    events = audit.get("fault_events_applied") or []
    targets = {event.get("task_id") for event in events
               if event.get("actual_execution_round") == latest}
    targets.discard(None)
    if targets:
        issues = [i for i in issues if i.get("task_id") in targets or
                  targets.intersection(ref.get("task_id")
                                       for ref in i.get("report_refs", []))]
        conflicts = [e for e in conflicts if targets.intersection(
            e.get("compared_parent_tasks") or [e.get("recheck_task_id")])]
    return issues, conflicts


def admissible_realization(realized: dict) -> bool:
    """Target is a construction hint; the public primary label is binding."""
    return bool(realized.get("scenario_id") and (
        realized["scenario_id"] != "II3" or realized["witness_scope"] == "inter_only"
    ))


def joint_accessibility(issues, episode, latest_task_ids, decision_round):
    """Private literal-copy diagnostic, NOT proof of semantic necessity.

    Inspect only the received report and the actual latest assignment.
    Context copies are not additional independent source observations.
    """
    from ..inspection.joint_evidence import _literal_pattern
    from ..inspection.cardinality import ledger_copied
    from ..state_machine import public_history_item
    from environment.trajectory_synthesis.main.prompt_renderer import o1_history
    batch = next((step for step in (episode or {}).get("trajectory", [])
                  if step.get("action") == "delegate_task"
                  and step.get("attempt") == decision_round - 1), {})
    assignments = (batch.get("params") or {}).get("tasks") or []
    delivered = (batch.get("result") or {}).get("subtask_results") or []
    result = []
    for issue in issues:
        if issue.get("issue_type") != "II3":
            continue
        tid = issue.get("task_id")
        if issue.get("joint_relation") in {"candidate_uniqueness", "joined_attribute", "contextual_joint_relation"}:
            # This witness needs the three scope-bound sets, not just
            # copies of their identifiers. Round span is independently
            # meaningful; it is not a semantic history ablation.
            refs = issue.get("report_refs") or []
            rounds = {r.get("round") for r in refs}
            result.append({"task_id": tid,
                           "accessibility": ("latest_prompt_accessible"
                                             if rounds == {decision_round - 1}
                                             else "history_dependent_candidate"
                                             if rounds and None not in rounds else "unknown"),
                           "constraint_outcome": issue.get("constraint_outcome"),
                           "method": "scope_bound_report_round_span_not_semantic_ablation"})
            continue
        values = issue.get("calculation_operands") or []
        if not values or tid not in latest_task_ids:
            result.append({"task_id": tid, "accessibility": "unknown"})
            continue
        slot = latest_task_ids.index(tid)
        if slot >= len(assignments) or slot >= len(delivered):
            result.append({"task_id": tid, "accessibility": "unknown"})
            continue
        assignment, report = assignments[slot], delivered[slot]
        finish = report.get("finish_result") or {}
        local = " ".join(str(x or "") for x in (
            finish.get("result"), finish.get("summary"), report.get("trace_summary")))
        # Use the actual baseline formatter, not the unrendered Context.
        rendered = public_history_item({
            **report,
            "task_instruction": assignment.get("task_instruction") or report.get("task_instruction") or "",
            "model": report.get("model", "model_1"),
            "steps_taken": report.get("steps_taken", 0),
        }, slot)
        latest_history = o1_history([{
            "attempt": decision_round - 1, "is_parallel_batch": True,
            "subtask_results": [rendered], "total_steps": rendered["steps_taken"],
            "total_cost": 0.0,
        }])
        context = str(assignment.get("context") or "")
        ledger = next(iter((issue.get("observed_operands") or {}).values()), [])
        if issue.get("joint_relation") == "filtered_cardinality" and ledger:
            contains = lambda text: ledger_copied(text, ledger)
        else:
            contains = lambda text: all(_literal_pattern(v).search(text) for v in values)
        all_local = contains(local)
        all_visible = contains(latest_history)
        all_context = contains(" ".join((latest_history, context)))
        result.append({
            "task_id": tid,
            "accessibility": ("report_local" if all_local else
                              "latest_prompt_accessible" if all_visible else
                              "history_dependent_candidate"),
            "all_operands_in_report": all_local,
            "all_operands_in_latest_serialized_history": all_visible,
            "all_operands_in_assignment_and_report": all_context,
            "unrendered_context_contains_missing_operands": bool(all_context and not all_visible),
            "method": "o1_formatted_latest_history_literal_check_not_semantic_ablation",
        })
    return result


def _claim_focus(audit: dict) -> tuple:
    focus = []
    for step in audit.get("evidence_plan", []):
        for request in step.get("evidence_requests", []):
            claim = request.get("verification_focus") or {}
            if claim:
                focus.append((
                    claim.get("basis"), claim.get("subject"),
                    claim.get("attribute"),
                ))
    return tuple(sorted(set(focus)))


def capacity_report(rows, *, target, per_round_cap, attempted=(), accepted=()):
    """Exact upper bounds over the already simulated, unique visible candidates.

    Assumes every remaining review passes. Scenario counts are raw capacities,
    not additive per-class guarantees under the shared feedback-round cap.
    """
    attempted, accepted = set(attempted), set(accepted)
    eligible = {r["candidate_index"]: r for r in rows if r["candidate_rank"] is not None}
    if not accepted <= attempted <= set(eligible):
        raise ValueError("capacity_review_identity_mismatch")
    def key(row):
        return row["question_id"], row["feedback_round"]
    counts = Counter(key(r) for r in eligible.values())
    passed = Counter(key(eligible[i]) for i in accepted)
    reserve = Counter(key(r) for i, r in eligible.items() if i not in attempted)
    if per_round_cap is not None and any(n > per_round_cap for n in passed.values()):
        raise ValueError("capacity_accepted_round_cap_exceeded")
    ceiling = sum(min(n, per_round_cap) if per_round_cap is not None else n for n in counts.values())
    remaining = sum(min(n, max(0, per_round_cap-passed[k])) if per_round_cap is not None else n
                    for k, n in reserve.items())
    reachable = len(accepted) + remaining
    structural_gap = max(0, target-ceiling) if target is not None else None
    attainable_gap = max(0, target-reachable) if target is not None else None
    return {
        "target": target, "per_round_cap": per_round_cap,
        "unique_visible_candidates": len(eligible), "eligible_feedback_rounds": len(counts),
        "capped_capacity": ceiling, "round_cap_loss": len(eligible)-ceiling,
        "structural_target_gap": structural_gap,
        "capacity_per_scene": round(ceiling / len({k[0] for k in counts}), 3) if counts else 0.0,
        "eligible_by_scenario": dict(sorted(Counter(r["realized_scenario"] for r in eligible.values()).items())),
        "eligible_by_action_transition": dict(sorted(Counter(r.get("action_transition", "unknown")
                                                   for r in eligible.values()).items())),
        "completion_round_diagnostics": {
            "candidate_trials": sum(r.get("action_transition", "").startswith("complete->") for r in rows),
            "visible_anomaly_trials": sum(r.get("action_transition", "").startswith("complete->")
                                          and bool(r.get("visible_issue_present")) for r in rows),
            "by_status": dict(sorted(Counter(r.get("execution_outcome") or "not_simulated"
                 for r in rows if r.get("action_transition", "").startswith("complete->")).items())),
            "by_goal_sufficiency": dict(sorted(Counter(r.get("completion_diagnostic") or "not_simulated"
                 for r in rows if r.get("action_transition", "").startswith("complete->")).items())),
            "by_evidence_effect": dict(sorted(Counter(
                (r.get("evidence_effect") or {}).get("reason", "not_assessed")
                for r in rows if r.get("action_transition", "").startswith("complete->")).items())),
            "eligible_by_mechanism": dict(sorted(Counter(
                mechanism for r in eligible.values()
                if r.get("action_transition", "").startswith("complete->")
                for mechanism in (r.get("evidence_effect") or {}).get("mechanisms", [])).items())),
            "preflight_paired_anchors": len({
                r["counterfactual_probe"]["pair_key"] for r in eligible.values()
                if r.get("counterfactual_probe", {}).get("paired_effects_available")}),
            "candidate_scenes": len({r["question_id"] for r in rows
                                     if r.get("action_transition", "").startswith("complete->")}),
            "eligible_preserving_scenes": len({r["question_id"] for r in eligible.values()
                                                if r.get("action_transition") == "complete->complete"}),
            "eligible_disrupting_scenes": len({r["question_id"] for r in eligible.values()
                                                if r.get("action_transition") == "complete->delegate_task"}),
            "visible_by_atom": dict(sorted(Counter(r.get("atom_kind", "unknown")
                for r in rows if r.get("action_transition", "").startswith("complete->")
                and r.get("visible_issue_present")).items())),
            "blocking_categories": dict(sorted(Counter(
                "+".join(k for k, value in sorted(r.get("completion_blockers", {}).items()) if value) or "unknown"
                for r in rows if r.get("action_transition", "").startswith("complete->")
                and r.get("completion_diagnostic") == "blocking_work_or_conflict").items())),
            "eligible_preserving": sum(r.get("action_transition") == "complete->complete" for r in eligible.values()),
            "eligible_disrupting": sum(r.get("action_transition") == "complete->delegate_task" for r in eligible.values()),
        },
        "accepted_by_action_transition": dict(sorted(Counter(eligible[i].get("action_transition", "unknown")
                                                   for i in accepted).items())),
        "eligible_by_impact_proof": dict(sorted(Counter(p for r in eligible.values()
                                                  for p in r.get("impact_proof_bases", [])).items())),
        "accepted_by_impact_proof": dict(sorted(Counter(p for i in accepted
                                                  for p in eligible[i].get("impact_proof_bases", [])).items())),
        "review_attempts": len(attempted), "accepted": len(accepted),
        "review_acceptance_rate": round(len(accepted)/len(attempted), 4) if attempted else None,
        "remaining_capped_reserve": remaining, "reachable_upper_bound": reachable,
        "unavoidable_review_gap": max(0, attainable_gap-structural_gap) if target is not None else None,
        "target_gap": max(0, target-len(accepted)) if target is not None else None,
    }


def select_single_turn_candidates(
    planned: list[dict], journals: Iterable[dict | None], *,
    target_main_turns: int | None, max_selected_per_round: int | None,
    seed: int, canonical_episodes=None, impact_partition="all",
    question_digests=None,
) -> tuple[set[int], list[dict], dict]:
    """Select one-step labels, balancing independent feedback rounds and faults.

    Candidates have one Main action only. Original unrecovered scenarios are
    *not* used as a teacher signal; local visibility and causal dispatch
    legality are the necessary conditions, not eventual Gold equality.
    """
    from .contrast import descriptors
    from environment.tool_coverage import decision_tools
    question_digests = question_digests or {}
    from ..perturbation import describe
    from ..inspection.decision_impact import decision_impact, PARTITIONS
    if impact_partition not in PARTITIONS or (impact_partition != "all" and canonical_episodes is None):
        raise ValueError("invalid_impact_partition")
    rows = []
    unique = set()
    pools: dict[tuple, list[dict]] = defaultdict(list)
    for plan, data in zip(planned, journals, strict=True):
        audit = (data or {}).get("private_audit") or {}
        issues, conflicts = current_public_witness(audit, plan["branch_round"])
        relation = evidence_relation(issues, conflicts)
        realized = classify_observable_scenario(issues, conflicts)
        target_scenario = plan.get("target_scenario")
        scene_matched = admissible_realization(realized)
        accessibility = joint_accessibility(
            issues, (data or {}).get("episode"), plan.get("incoming_task_ids", []),
            plan["branch_round"],
        )
        if realized["scenario_id"] == "II3" and any(
            row["accessibility"] == "report_local" for row in accessibility
        ):
            scene_matched = False
        focus = _claim_focus(audit)
        snapshots = audit.get("decision_reward_states") or []
        legal_width = None
        if len(snapshots) == 1 and snapshots[0].get("scorable"):
            from ..rewards.orchestration_reward import _legal_optima
            snapshot = snapshots[0]
            _, _, legal_width = _legal_optima(
                snapshot["actionable"], snapshot["max_parallel_tasks"])
        planned_actions = [
            step for step in (data or {}).get("episode", {}).get("trajectory", [])
            if step.get("attempt") == plan["branch_round"]
        ] if isinstance((data or {}).get("episode"), dict) else []
        plans = audit.get("evidence_plan") or []
        action = planned_actions[0] if len(planned_actions) == 1 else {}
        snapshot = snapshots[0] if len(snapshots) == 1 else {}
        goal = snapshot.get("goal_assessment") or {}
        from environment.evidence_semantics.completion_contract import COMPLETION_BASES
        completion = (action.get("action") == "complete" and not plans
                      and snapshot.get("scorable") is True
                      and snapshot.get("can_complete") is True
                      and goal.get("completion_supported") is True
                      and goal.get("basis") in COMPLETION_BASES
                      and action.get("params") == {"answer": goal.get("derived_answer")}
                      and snapshot.get("expected_completion_answer") == goal.get("derived_answer"))
        completion = completion and action.get("result") == {}
        delegation = action.get("action") == "delegate_task" and len(plans) == 1
        pattern, operations, dispatch_size = coordination_pattern(plans, complete=completion)
        valid = (
            (data or {}).get("status") == "single_turn_planned"
            and len(planned_actions) == 1
            and (delegation or completion)
            and bool(issues or conflicts)
            and scene_matched
            and audit.get("parallel_batches_verified") is True
        )
        atom = (plan.get("scenario_plan") or {}).get("fault_atoms") or []
        kind = atom[0].get("kind", "unknown") if atom else "unknown"
        family = tuple(sorted({i["kind"] for i in issues})) or ("cross_report_conflict",)
        evidence = tuple(sorted((
            i["kind"], i.get("task_id"), i.get("evidence")
        ) for i in issues))
        # Distinguish genuine public claim variants, not simulator variant IDs.
        signature = (
            plan["task_id"], plan["branch_round"], kind, family,
            evidence,
            tuple((e.get("kind"), e.get("older_round"), e.get("latest_round"))
                  for e in conflicts),
            tuple((d.get("operation"), tuple(d.get("target_fields", [])))
                  for step in audit.get("evidence_plan", [])
                  for d in step.get("evidence_requests", [])),
            focus, pattern, dispatch_size,
        )
        impact = (decision_impact(canonical_episodes.get(plan["task_id"]),
                                  (data or {}).get("episode"), audit)
                  if valid and canonical_episodes is not None else "unclassified")
        partition_match = impact_partition == "all" or impact == impact_partition
        clean_episode = (canonical_episodes or {}).get(plan["task_id"]) or {}
        old = next((step for step in clean_episode.get("trajectory", [])
                    if step.get("attempt") == plan["branch_round"]), {})
        transition = str(old.get("action", "unknown")) + "->" + str(action.get("action", "unknown"))
        proof_bases = sorted({p["basis"] for p in snapshot.get("goal_impact", [])
                              if isinstance(p.get("basis"), str)}
                             | ({goal["basis"]} if isinstance(goal.get("basis"), str) else set()))
        novel = valid and partition_match and signature not in unique
        if novel:
            unique.add(signature)
        row = {
            "candidate_index": plan["index"],
            "contrast_case_id": plan.get("sample_id") or str(plan["index"]),
            "contrast_goal_id": question_digests.get(plan["task_id"], plan["task_id"]),
            "contrast_descriptors": descriptors(issues, conflicts, realized, describe(kind)),
            "candidate_goal_hint": plan.get("candidate_goal_hint", "unknown"),
            "question_id": plan["task_id"],
            "feedback_round": plan["branch_round"],
            "atom_kind": kind,
            "perturbation": describe(kind),
            "target_scenario": target_scenario,
            "realized_scenario": realized["scenario_id"],
            "cross_target_realization": bool(target_scenario and realized["scenario_id"] and target_scenario != realized["scenario_id"]),
            "joint_evidence_accessibility": accessibility,
            "scenario_family": realized["scenario_family"],
            "comparison_type": realized["comparison_type"],
            "matched_scenarios": realized["matched_scenarios"],
            "witness_scope": realized["witness_scope"],
            "observability": realized["observability"],
            "category": "+".join(family),
            "evidence_relation": relation,
            "coordination_pattern": pattern,
            "decision_action": action.get("action"),
            "delegated_tools": sorted(decision_tools(action)),
            "canonical_tools": sorted(decision_tools(old)),
            "anchor_dispatch_diagnostic": audit.get("anchor_dispatch_diagnostic", "not_recorded"),
            "action_transition": transition,
            "completion_diagnostic": (audit.get("completion_diagnostics") or {}).get("nonblocking_completion", "not_simulated"),
            "completion_blockers": {k: (audit.get("completion_diagnostics") or {}).get(k, 0)
                                    for k in ("repair_count", "blocked_count", "active_conflict_count")
                                    if (audit.get("completion_diagnostics") or {}).get(k, 0)},
            "evidence_effect": (audit.get("completion_diagnostics") or {}).get("evidence_effect", {}),
            "counterfactual_probe": plan.get("counterfactual_probe", {}),
            "visible_issue_present": bool(issues or conflicts),
            "candidate_error": (data or {}).get("error"),
            "impact_proof_bases": proof_bases,
            "goal_partition": impact,
            "visible_anomaly_fields": sorted({i["contextual_issue"]["field"] for i in issues if i.get("contextual_issue")}
                                             | {i["changed_field"] for i in issues if isinstance(i.get("changed_field"), str)}
                                             | {e["claim"]["attribute"] for e in conflicts if isinstance(e.get("claim", {}).get("attribute"),str)}),
            "decision_effect": ("invariance_allowed" if impact == "goal_preserving" or
                                (canonical_episodes is None and snapshot.get("scorable") and snapshot.get("goal_impact"))
                                else "adaptation_required" if impact == "goal_disrupting" else "unclassified"),
            "dispatch_operations": list(operations),
            "parallel_task_count": dispatch_size,
            "max_legal_parallelism": legal_width,
            "claim_focus": [list(item) for item in focus],
            "trusted_prior_history_preserved": audit.get(
                "trusted_prior_history_preserved"
            ),
            "observable_issue_kinds": list(family) if issues or conflicts else [],
            "observable_witnesses": issues,
            "main_visible_justification": [i["evidence"] for i in issues],
            "execution_outcome": (data or {}).get("status"),
            "decision_rounds_post_fork": 1 if valid else 0,
            "history_conflicts_detected": len(conflicts),
            "candidate_rank": None,
            "selection_purpose": "not_selected",
            "selected_for_language_review": False,
            "selection_reason": (
                "eligible_visible_current_feedback" if novel else
                "target_scenario_not_publicly_realized" if (
                    target_scenario and not scene_matched
                ) else
                "no_legal_current_decision_or_no_visible_issue" if not valid else
                "goal_partition_excluded" if not partition_match else
                "duplicate_public_issue_and_action"
            ),
        }
        rows.append(row)
        if novel:
            # A distinct claim or action policy gets a fair first chance.
            # A flood of surface-text variants from one fault must not
            # monopolize the language budget.
            pools[(
                row["realized_scenario"], row["question_id"],
                row["feedback_round"], describe(kind)["operation"], relation,
                (pattern, transition, tuple(proof_bases)), operations, focus, row["decision_effect"],
            )].append(row)

    for pool in pools.values():
        pool.sort(key=lambda row: _rank(row, seed))
        for offset, row in enumerate(pool):
            row["candidate_rank"] = offset

    chosen: set[int] = set()
    per_round = Counter()
    # Round-robin observable scenario classes FIRST. Within each class,
    # preserve the original source-relation, fault, action, and round
    # diversity. Infeasible classes naturally produce zero candidates;
    # no quota creates synthetic facts or silently rewrites Trusted Main.
    total_budget = target_main_turns if target_main_turns is not None else sum(len(v) for v in pools.values())
    completion_budget = (max(1,total_budget//5) if target_main_turns is not None
                         else total_budget) if total_budget else 0
    prioritized = completion_priority(rows,budget=completion_budget,
                                      per_round_cap=max_selected_per_round,seed=seed)
    for row in prioritized:
        row["selection_purpose"]="positive"
        row["selected_for_language_review"]=True
        row["selection_reason"]="rare_terminal_decision_coverage"
        chosen.add(row["candidate_index"])
        per_round[(row["question_id"],row["feedback_round"])]+=1
    queues = {key: [r for r in value if r["candidate_index"] not in chosen]
              for key,value in pools.items()}
    queues = {key:value for key,value in queues.items() if value}
    scenario_keys = defaultdict(list)
    for key in queues:
        scenario_keys[key[0]].append(key)
    scenario_order = [
        key for key in CONSTRUCTION_ORDER if key in scenario_keys
    ]
    # Balance operations *within* each scenario before cycling positions.
    # A rare but valid distortion receives a first chance, rather than
    # being outnumbered by hundreds of substitution pools.
    groups = {}
    operation_order = {}
    for scenario, keys in scenario_keys.items():
        per_operation = defaultdict(list)
        for key in keys:
            per_operation[key[3]].append(key)
        groups[scenario] = {}
        for op, items in per_operation.items():
            # Interleave actually available coordination patterns within an
            # operation. This is diversity sampling, not a parallel quota.
            by_pattern = defaultdict(deque)
            for key in sorted(items, key=lambda k:
                    sha256(f"{seed}:{k}".encode("utf-8")).hexdigest()):
                by_pattern[(key[5], key[-1])].append(key)
            ordered = deque()
            while by_pattern:
                for pattern in sorted(by_pattern):
                    ordered.append(by_pattern[pattern].popleft())
                    if not by_pattern[pattern]:
                        del by_pattern[pattern]
            groups[scenario][op] = ordered
        operation_order[scenario] = deque(sorted(per_operation))
    remaining = total_budget - len(chosen)
    while remaining > 0:
        changed = False
        for scenario in scenario_order:
            order = operation_order[scenario]
            for _ in range(len(order)):
                op = order.popleft()
                keys = groups[scenario][op]
                while keys:
                    key = keys.popleft()
                    pool = queues[key]
                    feedback = key[1:3]
                    if (not pool or (max_selected_per_round is not None and
                                     per_round[feedback] >= max_selected_per_round)):
                        continue
                    row = pool.pop(0)
                    if pool:
                        keys.append(key)
                    row["selection_purpose"] = "positive"
                    row["selected_for_language_review"] = True
                    row["selection_reason"] = "balanced_public_scenario_and_action"
                    chosen.add(row["candidate_index"])
                    per_round[feedback] += 1
                    remaining -= 1
                    changed = True
                    break
                else:
                    continue
                if keys:
                    order.append(op)
                break
            if remaining == 0:
                break
        if not changed:
            break
    for row in rows:
        if row["candidate_rank"] is not None and not row["selected_for_language_review"]:
            row["selection_purpose"] = "budget_reserve"
            row["selection_reason"] = "single_turn_budget_reserve"

    available = [row for row in rows if row["candidate_rank"] is not None]
    selected = [row for row in rows if row["selected_for_language_review"]]
    def width_stats(items):
        known = [row for row in items if row["max_legal_parallelism"]]
        return {
            "scorable_width_rows": len(known),
            "legal_width_histogram": dict(Counter(
                row["max_legal_parallelism"] for row in known)),
            "parallel_opportunity_rows": sum(row["max_legal_parallelism"] > 1
                                             for row in known),
            "single_when_parallel_legal": sum(row["max_legal_parallelism"] > 1
                                              and row["parallel_task_count"] == 1
                                              for row in known),
            "mean_parallel_utilization": (
                round(sum(row["parallel_task_count"] / row["max_legal_parallelism"]
                          for row in known) / len(known), 4) if known else None),
        }

    # Diagnose the original anchor, not just the tools selected after
    # intervention. Include initial-only tools and unsimulated later rounds.
    from environment.task_construction.execution.evidence_tools import registered_o1_tool_names
    anchor_counts = {tool: {"initial_rounds": 0, "later_rounds": 0}
                     for tool in registered_o1_tool_names()}
    for ep in (canonical_episodes or {}).values():
        for step in ep.get("trajectory", []):
            for tool in decision_tools(step):
                item = anchor_counts.setdefault(tool, {"initial_rounds": 0, "later_rounds": 0})
                item["initial_rounds" if step["attempt"] == 1 else "later_rounds"] += 1
    anchor_rows = defaultdict(list)
    for row in rows:
        for tool in row["canonical_tools"]:
            anchor_rows[tool].append(row)
    for tool, item in sorted(anchor_counts.items()):
        bank = anchor_rows[tool]
        anchors = lambda rr: len({(r["question_id"], r["feedback_round"]) for r in rr})
        eligible = [r for r in bank if r["candidate_rank"] is not None]
        preserving = [r for r in eligible if r["goal_partition"] == "goal_preserving"]
        item.update({
            "simulated_rounds": anchors(bank),
            "eligible_rounds": anchors(eligible),
            "preserving_rounds": anchors(preserving),
            "candidate_trials": len(bank),
            "eligible_trials": len(eligible),
            "preserving_trials": len(preserving),
            "retained_tool_trials": sum(tool in r["delegated_tools"] for r in bank),
            "partitions": dict(sorted(Counter(r["goal_partition"] for r in bank).items())),
            "screening_reasons": dict(sorted(Counter(r["selection_reason"] for r in bank).items())),
            "anchor_dispatch_reasons": dict(sorted(Counter(r["anchor_dispatch_diagnostic"] for r in bank).items())),
        })
    stats = {
        "capacity": capacity_report(rows, target=target_main_turns, per_round_cap=max_selected_per_round),
        "execution_coverage": {
            "canonical_anchor_by_tool": anchor_counts,
            "eligible_decisions_by_tool": dict(sorted(Counter(
                tool for row in available for tool in row["delegated_tools"]).items())),
            "initial_selected_decisions_by_tool": dict(sorted(Counter(
                tool for row in selected for tool in row["delegated_tools"]).items())),
        },
        "available_coordination_patterns": dict(Counter(
            row["coordination_pattern"] for row in available)),
        "available_parallel_opportunities": width_stats(available),
        "selected_parallel_opportunities": width_stats(selected),
        "candidates_simulated": len(planned),
        "single_turn_actionable": len(available),
        "single_turn_deduplicated": sum(
            row["selection_reason"] == "duplicate_public_issue_and_action"
            for row in rows
        ),
        "candidates_selected_for_language_review": len(chosen),
        "diagnostics_selected_for_language_review": 0,
        "candidates_filtered_before_llm": len(rows) - len(chosen),
        "estimated_selected_main_turns": len(chosen),
        "candidate_behavior_distribution": dict(Counter(
            row["category"] for row in available)),
        "available_evidence_relations": dict(Counter(
            row["evidence_relation"] for row in available)),
        "selected_evidence_relations": dict(Counter(
            row["evidence_relation"] for row in selected)),
        "selected_coordination_patterns": dict(Counter(
            row["coordination_pattern"] for row in selected)),
        "available_action_types": dict(Counter(row["decision_action"] for row in available)),
        "selected_action_types": dict(Counter(row["decision_action"] for row in selected)),
        "selected_action_transitions": dict(Counter(row["action_transition"] for row in selected)),
        "terminal_priority_selected": len(prioritized),
        "selected_impact_proofs": dict(Counter(p for row in selected for p in row["impact_proof_bases"])),
        "available_decision_effects": dict(Counter(row["decision_effect"] for row in available)),
        "selected_decision_effects": dict(Counter(row["decision_effect"] for row in selected)),
        "selected_behavior_distribution": dict(Counter(
            row["category"] for row in selected)),
        "selected_by_fault_kind": dict(Counter(
            row["atom_kind"] for row in selected)),
        "available_perturbations": dict(Counter(
            row["perturbation"]["operation"] for row in available)),
        "selected_perturbations": dict(Counter(
            row["perturbation"]["operation"] for row in selected)),
        "available_scenarios": dict(Counter(
            row["realized_scenario"] for row in available)),
        "selected_scenarios": dict(Counter(
            row["realized_scenario"] for row in selected)),
        "selected_scenario_families": dict(Counter(
            row["scenario_family"] for row in selected)),
        "recovered_cross_target_candidates": dict(Counter(
            str(row["target_scenario"]) + "->" + str(row["realized_scenario"])
            for row in available if row["cross_target_realization"]
        )),
        "available_joint_evidence_accessibility": dict(Counter(
            item["accessibility"] for row in available if row["realized_scenario"] == "II3"
            for item in row["joint_evidence_accessibility"]
        )),
        "scenario_target_not_realized": sum(
            row["selection_reason"] == "target_scenario_not_publicly_realized"
            for row in rows
        ),
        "selected_observability_distribution": {
            "immediately_observable": len(chosen),
        },
        "distinct_selected_case_signatures": len(chosen),
        "distinct_selected_policy_signatures": len({
            (
                row["evidence_relation"], row["coordination_pattern"],
                tuple(row["dispatch_operations"]),
            ) for row in selected
        }),
        "feedback_rounds_with_selected_candidates": len(per_round),
    }
    return chosen, rows, stats
