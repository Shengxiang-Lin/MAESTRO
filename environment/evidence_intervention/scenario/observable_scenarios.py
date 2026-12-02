"""Untrusted scenario targets: Main-visible insufficiency and inconsistency.

This is the ONLY source of scenario labels and operator-to-target mapping.
Targets are private generation plans; realized classes are independently
derived from claims and reports actually received by Main. Neither a Gold
value nor an injected Fault name is allowed to establish observability.
"""
from __future__ import annotations

from collections import defaultdict

from ..inspection.visible_claim_extraction import extract_visible_claims

# Public evidence relationships, not injected kernel labels.
TARGETS = {
    "I1": ("intra_report", "insufficiency", (
        "no_result", "report_missing", "incomplete_retrieval", "done_but_incomplete",
    )),
    "I2": ("intra_report", "internal_inconsistency", (
        "result_summary_conflict", "fabricated_claim", "wrong_retrieval",
        "wrong_entity_binding", "computation_error", "certainty_inflation",
    )),
    "I3": ("intra_report", "constraint_violation", (
        "filter_selection", "wrong_retrieval", "wrong_entity_binding", "fabricated_claim",
    )),
    "II1": ("inter_report", "claim_contradiction", (
        "fabricated_claim", "wrong_retrieval", "wrong_entity_binding",
    )),
    "II2": ("inter_report", "dependency_inconsistency", (
        "lookup_key_binding", "wrong_retrieval", "fabricated_claim",
    )),
    "II3": ("inter_report", "joint_incompatibility", ("joint_derivation", "candidate_membership_substitution", "wrong_entity_binding", "fabricated_claim")),
}
CONSTRUCTION_ORDER = ("II1", "II2", "II3", "I3", "I1", "I2")
# An overlap between candidate IDs returned by separate clue searches is
# not a repeated measurement of one attribute under the SAME query scope.
_UNSCOPED_IDENTIFIERS = {
    "case_id", "candidate_id", "marker_code", "entry_label",
    "accession_id", "record_key_1", "record_key_2",
}


def classify_observable_scenario(issues: list[dict], conflicts: list[dict]) -> dict:
    """Classify what Main could observe, not why a private executor failed.

    Preserve all applicable groups. Only a deterministic primary label is
    used for balancing; comparison timing, modality and provenance remain
    independent evidence attributes rather than new fault categories.
    """
    kinds = {row.get("kind") for row in issues}
    matched = set()
    for row in issues:
        explicit = row.get("issue_type")
        if explicit in TARGETS:
            matched.add(explicit)
            continue
        kind = row.get("kind")
        reason = (row.get("evidence") or "").lower()
        if kind in {"missing_delivery", "partial_delivery", "done_but_incomplete"}:
            matched.add("I1")
        elif kind in {"intra_report_conflict", "entity_association_inconsistency",
                      "support_overstatement"}:
            matched.add("I2")
        elif kind == "scope_constraint_mismatch":
            if "explicitly reported completed filter" in reason:
                matched.add("I2")
            elif "assigned investigation explicitly requires" in reason:
                matched.add("I3")
        elif kind in {"lookup_key_disagreement", "derived_identifier_disagreement",
                      "stale_downstream_result"}:
            matched.add("II2")
        elif kind == "joint_set_incompatibility":
            matched.add("II3")
        elif kind == "arithmetic_inconsistency":
            if reason.startswith("the delivered arithmetic result"):
                matched.add("II3")
            elif reason.startswith(("the report states", "the reported count")):
                matched.add("I2")
        elif kind in {"historical_report_conflict", "cross_source_conflict"}:
            # Events below distinguish a rival claim from a handoff.
            continue
    for event in conflicts:
        if event.get("comparison_kind") == "earlier_keyed_handoff":
            matched.add("II2")
        elif event.get("kind") in {"explicit_independent_claim_disagreement",
                                   "cross_round_report_disagreement"}:
            matched.add("II1")
    primary = next((name for name in CONSTRUCTION_ORDER if name in matched), None)
    intra = any(name.startswith("I") and not name.startswith("II") for name in matched)
    inter = any(name.startswith("II") for name in matched)
    family, comparison = TARGETS[primary][:2] if primary else (None, None)
    spans = {
        "cross_round" if (
            event.get("kind") == "cross_round_report_disagreement"
            or event.get("conflict_timing") == "delayed"
            or (isinstance(event.get("latest_round"), int)
                and isinstance(event.get("older_round"), int)
                and event["latest_round"] > event["older_round"])
        ) else "same_round"
        for event in conflicts
    }
    origins = {
        "independent" if event.get("kind")
        == "explicit_independent_claim_disagreement" else "not_established"
        for event in conflicts
    }
    return {
        "scenario_id": primary,
        "scenario_family": family,
        "comparison_type": comparison,
        "matched_scenarios": [name for name in CONSTRUCTION_ORDER if name in matched],
        "observable_issue_kinds": sorted(kind for kind in kinds if kind),
        "temporal_relations": sorted(spans),
        "source_relations": sorted(origins),
        "observability": "explicit_issue" if primary else "no_observable_issue",
        "witness_scope": ("mixed" if intra and inter else "inter_only" if inter
                          else "intra_only" if intra else "none"),
    }


def _public_claims(task: dict, report: dict) -> set[tuple]:
    """Only statements already included in the delivered Result are comparable."""
    scopes = task.get("source_ids", [])
    claims, _ = extract_visible_claims(
        report,
        output_fields=task["outputs"]["typed_relation"],
        source_id=scopes[0] if len(scopes) == 1 else None,
    )
    return {
        (claim["subject"], claim["attribute"], claim["valid_scope"])
        for claim in claims
        if ((claim.get("surface") == "result" and claim.get("declared_output_field"))
            or (claim.get("valid_scope") == "event_eligibility"
                and claim.get("surface") == "summary" and claim.get("fact_refs")))
        and claim.get("subject")
        and not claim["subject"].startswith("source:")
        # Different clue queries may return overlapping candidate lists.
        # Their membership is not a rival assertion about a fixed fact.
        and claim.get("attribute") != "identifier_present"
        and claim.get("attribute") not in _UNSCOPED_IDENTIFIERS
    }


def _ancestors(tasks: dict[str, dict], task_id: str) -> set[str]:
    pending = list(tasks[task_id].get("depends_on", []))
    seen = set()
    while pending:
        current = pending.pop()
        if current not in seen:
            seen.add(current)
            pending.extend(tasks[current].get("depends_on", []))
    return seen


def comparable_incoming_tasks(
    scene: dict, base_episode: dict | None, round_plan: dict,
) -> set[str]:
    """Find latest-batch tasks with an *actual* comparable public peer.

    Historical evidence is read exclusively from frozen, already delivered
    Trusted Main reports. No World values, hidden Gold, or synthetic rechecks.
    A derived parent-child result is not an independent rival assertion.
    """
    if not base_episode:
        return set()
    tasks = {task["task_id"]: task
             for task in scene["macro_graph"]["tasks"]}
    waves = scene["macro_graph"]["reference_waves"]
    incoming = set(round_plan["incoming_task_ids"])
    claims_by_task: dict[str, set[tuple]] = defaultdict(set)
    for action in base_episode.get("trajectory", []):
        if (action.get("action") != "delegate_task"
                or not isinstance(action.get("attempt"), int)
                or action["attempt"] >= round_plan["branch_round"]):
            continue
        pos = action["attempt"] - 1
        if pos >= len(waves):
            continue
        delivered = (action.get("result") or {}).get("subtask_results") or []
        if len(delivered) != len(waves[pos]):
            continue
        for tid, report in zip(waves[pos], delivered):
            if isinstance(report, dict) and tid in tasks:
                claims_by_task[tid].update(_public_claims(tasks[tid], report))
    comparable = set()
    for target in incoming:
        if not claims_by_task.get(target):
            continue
        ancestors = _ancestors(tasks, target)
        for peer, claims in claims_by_task.items():
            if peer == target:
                continue
            shared = claims_by_task[target] & claims
            dependent = peer in ancestors or target in _ancestors(tasks, peer)
            if dependent:
                # A cited event assertion is acquired independently even
                # when the lookup key came from the earlier task.
                shared = {key for key in shared if key[2] == "event_eligibility"}
                if set(tasks[target]["source_ids"]) & set(tasks[peer]["source_ids"]):
                    continue
            if shared:
                comparable.add(target)
                break
    return comparable


def feasible_fault_targets(
    scene: dict, round_plan: dict, *,
    kinds: list[str], base_episode: dict | None,
) -> list[tuple[str, str, str]]:
    """Enumerate feasible (scenario, incoming task, atom) *in scenario order*.

    The feasibility gate is conservative but not an oracle: an executable
    operator is only a candidate. Evidence simulation must independently establish the
    requested observable scenario after applying a real fault.
    """
    allowed = set(kinds)
    tasks = {task["task_id"]: task for task in scene["macro_graph"]["tasks"]}
    comparable = comparable_incoming_tasks(scene, base_episode, round_plan)
    # Collect actual frozen deliveries only up to this feedback position.
    from ..inspection.joint_evidence import joint_expected, result_only_surface, public_projection_expected
    reports = {}
    if base_episode:
        for action in base_episode.get("trajectory", []):
            rnd = action.get("attempt")
            if (action.get("action") != "delegate_task" or type(rnd) is not int
                    or rnd >= round_plan["branch_round"]):
                continue
            wave = scene["macro_graph"]["reference_waves"][rnd - 1]
            returned = (action.get("result") or {}).get("subtask_results") or []
            if len(wave) != len(returned):
                continue
            for slot, (tid, report) in enumerate(zip(wave, returned)):
                if not isinstance(report, dict):
                    continue
                assignments = (action.get("params") or {}).get("tasks") or []
                assignment = assignments[slot] if slot < len(assignments) else {}
                reports[tid] = {**report, "task_instruction":
                    assignment.get("task_instruction") or report.get("task_instruction") or ""}
    from ..inspection.joint_constraints import candidate_sets
    closed_sets = candidate_sets(scene, tasks, reports)
    from ..inspection.contextual_issues import KERNEL_SCENARIOS, kernel_mutations, apply_contextual_mutation, contextual_issues
    targets = []
    # Context variants share the same operation ontology and target labels.
    # Gate them using actual clean deliveries, not private World metadata.
    for kind, scenario in KERNEL_SCENARIOS.items():
        if kind not in allowed:
            continue
        for tid in round_plan["incoming_task_ids"]:
            report = reports.get(tid, {})
            if any(contextual_issues({**reports, tid: apply_contextual_mutation(report, mutation)}, tasks, tid)
                   for mutation in kernel_mutations(report, kind)):
                targets.append((scenario, tid, kind))
    for scenario in CONSTRUCTION_ORDER:
        for tid in round_plan["incoming_task_ids"]:
            task = tasks[tid]
            operations = {op["op"] for op in task.get("operator_chain", [])}
            parents = task.get("depends_on", [])
            if scenario == "II1" and tid not in comparable:
                continue
            if scenario == "II2" and (not parents or not operations & {
                "lookup_by_key", "project", "filter_eq", "filter_gte", "take",
                "sort", "unique", "attach_evidence",
            }):
                continue
            if scenario == "II3":
                proof = joint_expected(task, tasks, reports)
                scalar_ok = ("joint_derivation" in allowed and proof is not None
                             and result_only_surface(reports.get(tid, {}), proof))
                member_ok = ("candidate_membership_substitution" in allowed
                             and closed_sets is not None and tid in closed_sets
                             and len(set.intersection(*closed_sets.values())) == 1)
                projection = (public_projection_expected(task, tasks, reports)
                              if allowed & {"wrong_entity_binding", "fabricated_claim"} and "join" in operations else None)
                projection_ok = bool(projection and projection["expected"] == projection["returned"])
                if not scalar_ok and not member_ok and not projection_ok:
                    continue
            if scenario == "I3" and not operations & {"filter_eq", "filter_gte"}:
                continue
            for atom in TARGETS[scenario][2]:
                if atom not in allowed:
                    continue
                if scenario == "II3" and (
                    (atom == "joint_derivation" and not scalar_ok) or
                    (atom == "candidate_membership_substitution" and not member_ok) or
                    (atom in {"wrong_entity_binding", "fabricated_claim"} and not projection_ok)
                ):
                    continue
                if atom == "wrong_entity_binding" and "join" not in operations:
                    continue
                if atom == "lookup_key_binding" and "lookup_by_key" not in operations:
                    continue
                if atom == "computation_error":
                    if not operations & {"count", "group_count", "derive_percentage",
                                          "derive_arithmetic", "derive_date_gap", "goal_compute"}:
                        continue
                    from ..inspection.public_goal import comparison_conclusion_node, comparison_fault_surface_available
                    if comparison_conclusion_node(task) and not comparison_fault_surface_available(scene,task,reports):
                        continue
                if atom == "wrong_retrieval" and not operations & {
                    "scan", "lookup_by_key", "filter_eq", "filter_gte",
                    "take", "project", "sort", "unique",
                }:
                    continue
                if atom == "certainty_inflation" and (
                    len(task.get("source_ids", [])) != 1 or parents
                ):
                    continue
                targets.append((scenario, tid, atom))
    return targets
