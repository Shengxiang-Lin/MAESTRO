"""Enumerate executable one-atom, Main-visible scenario targets.

The frozen Trusted Main history and Macro DAG are never rewritten. A candidate
becomes positive only when the Untrusted evidence simulation public-witness check succeeds.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import random
from collections import deque

from environment.task_construction.execution.program_ir import ProgramError
from environment.evidence_intervention.runtime.atomic_faults import AtomicFault, ATOM_TO_MODE
from environment.evidence_intervention.runtime.faults import FaultUnsupported, run_attempt
from environment.task_construction.execution import program_ir
from .scenario_generator import make_scenario
from ..inspection.history_reports import delivered_prefix
from .observable_scenarios import (
    CONSTRUCTION_ORDER, feasible_fault_targets,
)


_VARIANT_KINDS = {
    "wrong_retrieval", "wrong_entity_binding", "computation_error", "joint_derivation",
    "candidate_membership_substitution",
    "fabricated_claim", "result_summary_conflict", "lookup_key_binding", "filter_selection",
    "legacy_wrong_evidence",
}


def _clean_products(scene: dict) -> dict:
    tasks = {row["task_id"]: row for row in scene["macro_graph"]["tasks"]}
    products = {}
    for wave in scene["macro_graph"]["reference_waves"]:
        for tid in wave:
            task = tasks[tid]
            products[tid], _ = run_attempt(
                task, parents=[products[pid] for pid in task["depends_on"]],
                sources={
                    sid: scene["world"]["sources"][sid]
                    for sid in task["source_ids"]
                },
            )
    return products


def _candidate_is_real(scene: dict, task: dict, kind: str, variant: int,
                       products: dict, *, metadata=None) -> bool:
    try:
        atom = AtomicFault(
            kind, task["task_id"], origin_round=1,
            variant_index=variant,
        )
        mutated, runtime = run_attempt(
            task, parents=[products[pid] for pid in task["depends_on"]],
            sources={
                sid: scene["world"]["sources"][sid]
                for sid in task["source_ids"]
            },
            fault=atom.as_legacy_fault(),
        )
    except (FaultUnsupported, ProgramError, ValueError, TypeError,
            KeyError, IndexError, ZeroDivisionError):
        return False
    if metadata is not None:
        metadata.update(runtime)
    if kind in {"no_result", "incomplete_retrieval",
                "done_but_incomplete"}:
        return (
            mutated is None if kind == "no_result"
            else runtime.get("status") == "partial"
            and (kind != "done_but_incomplete"
                 or runtime.get("reported_status") == "done")
        )
    if kind in {"wrong_retrieval", "wrong_entity_binding",
                "computation_error", "joint_derivation", "candidate_membership_substitution", "lookup_key_binding", "filter_selection", "legacy_wrong_evidence"}:
        return (
            mutated is not None
            and program_ir.relation_rows(mutated) != program_ir.relation_rows(
                products[task["task_id"]]
            )
        )
    return runtime.get("report_fault_kind") == kind


def _parent_projection_candidate(task, tasks, reports, product, runtime, target):
    """Preflight a parent-derived report using only received public operands.

    The actual simulator still owns scenario/impact admission. This gate
    avoids spending the native relation budget on private-only distractors
    or a different visible anomaly family.
    """
    from types import SimpleNamespace
    from environment.evidence_semantics.report_surface import delivered_records
    from ..reporting.faults import render_report_fault
    from ..inspection.projection import public_projection_witness
    payload = runtime.get("report_fault_payload") or {}
    field, value = payload.get("field"), payload.get("replacement")
    refs = set(payload.get("source_fact_refs", []))
    if not refs:
        return False
    for pid in task["depends_on"]:
        finish = (reports.get(pid, {}).get("finish_result") or {})
        if finish.get("status") != "done":
            continue
        rows = delivered_records(finish.get("result") or "") or []
        if any(field in row["values"]
               and (type(row["values"][field]), row["values"][field]) == (type(value), value)
               and set(row.get("source_fact_refs", [])) == refs for row in rows):
            break
    else:
        return False
    tid = task["task_id"]
    if tid not in reports:
        return False
    try:
        changed, _ = render_report_fault(reports[tid], SimpleNamespace(
            runtime=runtime, product=product, status="done"))
    except (KeyError, TypeError, ValueError, IndexError):
        return False
    witness = public_projection_witness(task, tasks, {**reports, tid: changed})
    return bool(witness and witness["issue_type"] == target
                and witness["changed_field"] == field)


def _field_sampling_hint(scene, tasks, task_id, kind, runtime, *, public_reports=None):
    """Rank a candidate before full replay; never assign a training label.

    Only localized, known field mutations have a useful structural hint.
    A field absent from all direct consumers is not automatically benign:
    the later public proof, anomaly scope, goal and legal decision still
    have to be checked on the actual delivered reports.
    """
    from environment.task_construction.execution.field_contract import output_field_role

    if kind in {"incomplete_retrieval", "done_but_incomplete"}:
        if runtime.get("delivery_fault_kind") != "field_not_delivered":
            return "unknown"
        fields = set(runtime.get("missing_fields", []))
    elif kind in {"fabricated_claim", "result_summary_conflict"}:
        payload = runtime.get("report_fault_payload") or {}
        compact = payload.get("compact_event_claim")
        field = payload.get("field") or (compact or {}).get("attribute")
        if compact and public_reports:
            from environment.task_construction.execution.field_contract import prior_constraint_support
            from ..inspection.goal_support import public_prior_constraint_support
            from ..reporting.faults import native_event_substitution
            contract = prior_constraint_support(scene, task_id, field)
            changed = native_event_substitution(public_reports.get(task_id, {}), compact)
            if contract and changed:
                support = public_prior_constraint_support(contract,
                    public_reports.get(contract["parent_task_id"], {}), changed, issue_type="II1")
                if support:
                    return ("noncritical_candidate" if support["constraint"]["satisfies_constraint"] == [True, True]
                            else "critical_candidate")
        fields = {field} if field else set()
    else:
        return "unknown"
    role = output_field_role(scene, task_id, fields)
    return {"required": "critical_candidate", "optional": "noncritical_candidate"}.get(role, "unknown")


def _prioritize_slots(ordered, hints, impact_partition):
    """Keep the original enumeration IDs and seed; change only selection order.

    Alternate three preferred candidates with one exploratory candidate when
    possible. The initial scenario-balanced ordering is preserved inside
    each queue. Unknown candidates take precedence over the opposite hint
    in the exploratory queue; no candidate is excluded merely by its hint.
    """
    slots = list(enumerate(ordered, 1))
    if impact_partition == "all":
        return slots
    preferred_hint = {"goal_preserving": "noncritical_candidate",
                      "goal_disrupting": "critical_candidate"}[impact_partition]
    preferred = deque((slot, item) for slot, item in slots
                      if hints.get(item) == preferred_hint)
    other = deque((slot, item) for slot, item in slots
                  if hints.get(item, "unknown") == "unknown")
    opposite = deque((slot, item) for slot, item in slots
                     if hints.get(item, "unknown") not in {preferred_hint, "unknown"})
    result = []
    while preferred or other or opposite:
        # Put exploration second so even a two-candidate budget keeps
        # one exploratory slot when both queues are available.
        if preferred:
            result.append(preferred.popleft())
        if other:
            result.append(other.popleft())
        elif opposite:
            result.append(opposite.popleft())
        for _ in range(2):
            if preferred:
                result.append(preferred.popleft())
        if not preferred and not other:
            result.extend(opposite)
            break
    return result


def _stable_candidate_order(
    candidates: list[tuple[str, str, int]], seed: int
) -> list[tuple[str, str, int]]:
    """Round-robin among faults rather than accidentally favoring Missing.

    Deterministic seeded ordering maintains source/task variety under a
    caller-configured hard cap.
    """
    from ..perturbation import describe
    by_kind = defaultdict(list)
    for item in candidates:
        by_kind[describe(item[1])["operation"]].append(item)
    rng = random.Random(seed)
    keys = sorted(by_kind)
    rng.shuffle(keys)
    for key in keys:
        by_kind[key].sort()
        rng.shuffle(by_kind[key])
    output = []
    while any(by_kind.values()):
        for key in keys:
            if by_kind[key]:
                output.append(by_kind[key].pop())
    return output



def _variant_count(
    scene: dict, task: dict, kind: str, products: dict,
    max_distractors: int | None,
) -> int:
    """One shared finite enumeration bound for both generation paths."""
    if kind in {"incomplete_retrieval", "done_but_incomplete"}:
        width = len(task["outputs"]["typed_relation"])
        return min(width, max_distractors) if max_distractors is not None else width
    if kind not in _VARIANT_KINDS:
        return 1
    if max_distractors is not None:
        return max_distractors
    if kind in {"computation_error", "joint_derivation"}:
        return 4
    source_rows = sum(
        len(scene["world"]["sources"][sid].get("observations", []))
        for sid in task.get("source_ids", [])
    )
    parent_rows = sum(
        len(program_ir.relation_rows(products[pid]))
        for pid in task.get("depends_on", [])
    )
    return max(1, (source_rows + parent_rows) *
               max(1, len(task["outputs"]["typed_relation"])))


def _enumerate_scenario_first(
    scene: dict, round_plan: dict, *,
    atomic_fault_kinds: list[str], max_candidates: int | None,
    max_distractors: int | None, seed: int, base_episode: dict | None,
    impact_partition: str = "all",
) -> list[dict]:
    """Current Untrusted main path: A/B1/B2/B3 -> legal operator -> public audit.

    No historical augmentation, extra Main delegation, future recovery
    rollout, or secret Gold is used to establish the *target* scenario.
    A target is only a plan until 4A independently verifies public issues.
    """
    public_reports = delivered_prefix(scene, base_episode, before_round=round_plan["branch_round"])
    targets = feasible_fault_targets(
        scene, round_plan, kinds=atomic_fault_kinds,
        base_episode=base_episode, reports=public_reports,
    )
    tasks = {task["task_id"]: task for task in scene["macro_graph"]["tasks"]}
    products = _clean_products(scene)
    seed_local = (
        seed + round_plan["scene_index"] * 1009
        + round_plan["branch_round"] * 92821
    )
    eligible = defaultdict(list)
    hints = {}
    effect_probes = {}
    terminal_anchor = bool(base_episode and any(
        step.get('attempt') == round_plan['branch_round'] and step.get('action') == 'complete'
        for step in base_episode['trajectory']))
    from environment.evidence_intervention.runtime.contextual_mutations import (
        KERNEL_SCENARIOS, kernel_mutations, apply_contextual_mutation,
    )
    from ..inspection.contextual_issues import contextual_issues
    from environment.task_construction.execution.field_contract import contextual_issue_role, prior_constraint_support
    from environment.evidence_intervention.inspection.goal_support import public_prior_constraint_support
    from environment.typed_evidence import NATIVE_TYPES
    field_contracts = {}
    for target, tid, kind in targets:
        if kind in KERNEL_SCENARIOS:
            report = public_reports.get(tid, {})
            # Enumerate the finite visible variants before applying the cap.
            # Otherwise catalog fields at the head of the list exhaust the
            # budget before native event/project attributes can be explored.
            buckets = defaultdict(deque)
            for variant, mutation in enumerate(kernel_mutations(report, kind)):
                changed = apply_contextual_mutation(report, mutation)
                issues = contextual_issues({**public_reports, tid: changed}, tasks, tid)
                if len(issues) != 1 or issues[0]["issue_type"] != target:
                    continue
                field = issues[0]["field"]
                role = contextual_issue_role(scene, tasks, {**public_reports, tid: changed}, issues[0],
                                             contracts=field_contracts)
                # A required attribute can be goal-invariant under an
                # already observed predicate. This is a ranking hint only;
                # full acquisition, issue, action and reward replay remain
                # the sole admission checks.
                issue=issues[0]
                if target in {"I1","II1"} and role!="optional":
                    contract=prior_constraint_support(scene,tid,field)
                    if contract:
                        support=public_prior_constraint_support(
                            contract,public_reports.get(contract["parent_task_id"],{}),changed,issue_type=target)
                        if support:
                            role=("optional" if target=="I1" or
                                  support["constraint"]["satisfies_constraint"]==[True,True] else "required")
                buckets[(field, role)].append(variant)
            preferred = {"goal_preserving": "optional", "goal_disrupting": "required"}.get(impact_partition)
            order = sorted(buckets, key=lambda k: (k[1] != preferred, k[0] not in NATIVE_TYPES, k))
            count = 0
            while order and (max_distractors is None or count < max_distractors):
                next_order = []
                for field, role in order:
                    if max_distractors is not None and count >= max_distractors:
                        break
                    bucket = buckets[(field, role)]
                    variant = bucket.popleft()
                    eligible[target].append((tid, kind, variant))
                    hints[(target, tid, kind, variant)] = {"required": "critical_candidate",
                        "optional": "noncritical_candidate"}.get(role, "unknown")
                    count += 1
                    if bucket:
                        next_order.append((field, role))
                order = next_order
            continue
        if kind == "candidate_membership_substitution":
            # Explore the finite, source-backed domain before the cap. Use
            # the clean prefix's actual delivered sets to balance both
            # possible public uniqueness violations, not private Gold.
            from ..inspection.joint_constraints import candidate_sets, member_variants, violation
            sets = candidate_sets(scene, tasks, public_reports)
            clean = products[tid]
            if not sets or sets.get(tid) != {row["values"]["case_id"] for row in clean.rows}:
                continue
            sources = {sid: scene["world"]["sources"][sid] for sid in tasks[tid]["source_ids"]}
            buckets = {"empty": [], "non_unique": []}
            for index, (row, value, _) in enumerate(member_variants(clean, sources)):
                changed = dict(sets)
                changed[tid] = sets[tid] - {clean.rows[row]["values"]["case_id"]} | {value}
                outcome = violation(changed)
                if outcome:
                    buckets[outcome].append(index)
            # Seed-independent alternating coverage of the two outcomes.
            ordered_members = []
            while any(buckets.values()):
                for bucket in buckets.values():
                    if bucket:
                        ordered_members.append(bucket.pop(0))
            for variant in ordered_members[:max_distractors]:
                if _candidate_is_real(scene, tasks[tid], kind, variant, products):
                    eligible[target].append((tid, kind, variant))
            continue
        if kind == 'result_summary_conflict' and terminal_anchor:
            from .counterfactual_candidates import report_effect_candidates
            choices = report_effect_candidates(scene, tasks[tid], products, public_reports,
                                                limit=max_distractors, partition=impact_partition)
            if choices is not None:
                for variant, descriptor in choices:
                    key = target, tid, kind, variant
                    eligible[target].append((tid, kind, variant))
                    hints[key] = {'invariant': 'noncritical_candidate',
                                  'output_sensitive': 'critical_candidate', 'constraint_sensitive': 'critical_candidate'}.get(descriptor['outcome'], 'unknown')
                    effect_probes[key] = descriptor
                continue
        for variant in range(_variant_count(
            scene, tasks[tid], kind, products, max_distractors,
        )):
            runtime = {}
            if _candidate_is_real(scene, tasks[tid], kind, variant, products,
                                  metadata=runtime):
                payload = runtime.get("report_fault_payload") or {}
                if (kind == "fabricated_claim" and payload.get("parent_derived")
                        and target in {"I3", "II2", "II3"}
                        and not _parent_projection_candidate(tasks[tid], tasks, public_reports,
                                                             products[tid], runtime, target)):
                    continue
                compact = payload.get("compact_event_claim")
                if compact:
                    # A native assertion fault is only feasible when the
                    # exact cited assertion was already delivered. Avoid
                    # dropping unrelated context or duplicating another
                    # explicitly sampled structured mutation.
                    from ..reporting.faults import native_event_substitution
                    from environment.trajectory_synthesis.subagent.catalog_context import parse_catalog
                    report = public_reports.get(tid, {})
                    changed = native_event_substitution(report, compact)
                    if target != "II1" or changed is None:
                        continue
                    if ("contextual_cross_claim" in atomic_fault_kinds and
                            parse_catalog((report.get("finish_result") or {}).get("summary")) and
                            contextual_issues({**public_reports, tid: changed}, tasks, tid)):
                        continue
                eligible[target].append((tid, kind, variant))
                if impact_partition != "all":
                    hints[(target, tid, kind, variant)] = _field_sampling_hint(
                        scene, tasks, tid, kind, runtime, public_reports=public_reports)
    # Interleave classes BEFORE applying the round cap. A large pool of
    # substitutes must not exhaust the budget for other relation targets.
    queues = {
        target: deque(_stable_candidate_order(
            eligible[target], seed_local + CONSTRUCTION_ORDER.index(target)))
        for target in CONSTRUCTION_ORDER
    }
    ordered = []
    while any(queues.values()):
        for target in CONSTRUCTION_ORDER:
            if queues[target]:
                ordered.append((target, *queues[target].popleft()))
    if not ordered:
        skipped = deepcopy(round_plan)
        skipped.update({
            "faults": [], "fault_mode": None,
            "skip_reason": "no_executable_scenario_target_on_returned_batch",
            "sample_id": round_plan["sample_id"] + "-candidate-none",
            "candidate_count_total": 0, "candidate_count_pruned": 0,
            "candidate_variant_index": None, "target_scenario": None,
        })
        skipped["scenario_plan"] = make_scenario(scene, skipped)
        return [skipped]
    ranked_slots = _prioritize_slots(ordered, hints, impact_partition)
    sampled = ranked_slots if max_candidates is None else ranked_slots[:max_candidates]
    trials = []
    for slot, (target, tid, kind, variant) in sampled:
        item = deepcopy(round_plan)
        item.update({
            "sample_id": round_plan["sample_id"] + f"-candidate-{slot:03d}",
            "target_scenario": target,
            "candidate_count_total": len(ordered),
            "candidate_count_pruned": len(ordered) - len(sampled),
            "candidate_variant_index": variant,
            "candidate_goal_hint": hints.get((target, tid, kind, variant), "unknown"),
            "skip_reason": None, "fault_mode": kind,
            "faults": [AtomicFault(
                kind, tid, origin_round=round_plan["branch_round"] - 1,
                seed=seed_local + slot, variant_index=variant,
            ).as_legacy_fault()],
        })
        if (target, tid, kind, variant) in effect_probes:
            item['counterfactual_probe'] = effect_probes[(target, tid, kind, variant)]
        item["scenario_plan"] = make_scenario(scene, item)
        item["scenario_plan"]["target_scenario"] = target
        trials.append(item)
    return trials


def enumerate_round_candidates(
    scene: dict, round_plan: dict, *,
    atomic_fault_kinds: list[str],
    max_candidates: int | None = None,
    max_distractors: int | None = None,
    seed: int = 17,
    base_episode: dict | None = None,
    impact_partition: str = "all",
) -> list[dict]:
    """Enumerate one-atom variants for a frozen latest-feedback batch.

    Untrusted has no delayed faults, historical prefix rewrites, synthetic
    witnesses, or multi-round continuation. Evidence simulation separately determines
    whether each target is actually observable to Main.
    """
    if impact_partition not in {"all", "goal_preserving", "goal_disrupting"}:
        raise ValueError("invalid_impact_partition")
    if ((max_candidates is not None and max_candidates < 1)
            or (max_distractors is not None and max_distractors < 1)):
        raise ValueError("candidate_exploration_limit_invalid")
    if any(kind not in ATOM_TO_MODE for kind in atomic_fault_kinds):
        raise ValueError("unsupported_candidate_kind")
    if round_plan["skip_reason"]:
        return [deepcopy(round_plan)]
    return _enumerate_scenario_first(
        scene, round_plan, atomic_fault_kinds=atomic_fault_kinds,
        max_candidates=max_candidates, max_distractors=max_distractors,
        seed=seed, base_episode=base_episode, impact_partition=impact_partition,
    )


def expand_all_rounds(
    scenes: list[dict], round_plans: list[dict], *,
    atomic_fault_kinds: list[str],
    max_candidates_per_round: int | None = None,
    max_distractors_per_fault: int | None = None,
    seed: int = 17,
    base: dict[str, dict] | None = None,
    impact_partition: str = "all",
) -> list[dict]:
    """Expand frozen feedback rounds without mutating their Trusted Main prefix."""
    expanded = []
    for original in round_plans:
        scene = scenes[original["scene_index"]]
        children = enumerate_round_candidates(
            scene, original, atomic_fault_kinds=atomic_fault_kinds,
            max_candidates=max_candidates_per_round,
            max_distractors=max_distractors_per_fault,
            seed=seed, base_episode=(base or {}).get(scene["task_id"]),
            impact_partition=impact_partition,
        )
        for child in children:
            child["index"] = len(expanded)
            child["scenario_plan"]["scenario_id"] = child["sample_id"]
            expanded.append(child)
    return expanded
