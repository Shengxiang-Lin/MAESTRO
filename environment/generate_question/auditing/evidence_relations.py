"""Offline structural validation of the opt-in public joint candidate contract.

The private replay proves clean task necessity and a hypothetical single
substitution opportunity; it does not establish a published Stage-4 witness.
"""
from itertools import combinations
from environment.generate_question.planning.evidence_plan import (
    JOINT_CANDIDATES, JOINT_CANDIDATES_RULE,
)


def audit_evidence_relations(scene):
    plan = scene["problem_spec"]["macro_plan"]
    tasks = [t for t in plan["macro_tasks"] if t["operation"] == "match_clues"]
    ids = ["work_" + t["macro_id"] for t in tasks]
    lookup = {r["task_id"]: r for r in scene["task_feedback"]}
    card = scene.get("public", {}).get("task_input", {})
    scopes = [set(t["source_scope"]) for t in tasks]
    identify = [t for t in plan["macro_tasks"] if t["operation"] == "identify_project"]
    valid = (
        plan.get("relation_profile") == JOINT_CANDIDATES
        and len(tasks) == 3
        and all(not t["depends_on"] and t["output_schema"] == {"case_id": "str"} for t in tasks)
        and all(len(s) == 2 for s in scopes)
        and all(not a & b for a, b in combinations(scopes, 2))
        and len(identify) == 1
        and set(identify[0]["depends_on"]) == {t["macro_id"] for t in tasks}
        and len(card.get("observations", [])) == 7
        and card["observations"][-1] == {"modality": "text", "content": JOINT_CANDIDATES_RULE}
    )
    if not valid:
        return {"profile": JOINT_CANDIDATES, "passed": False, "reason": "public_scope_or_topology"}
    sets = []
    for tid in ids:
        rows = lookup[tid]["workproduct"]
        vals = [r["values"]["case_id"] for r in rows]
        if not vals or len(set(vals)) != len(vals):
            return {"profile": JOINT_CANDIDATES, "passed": False, "reason": "invalid_candidate_sets"}
        sets.append(set(vals))
    common = set.intersection(*sets)
    pairs = [len(a & b) for a, b in combinations(sets, 2)]
    domain = set(plan["world_binding"]["all_cases"])
    # One hypothetical membership substitution, not an executed attack.
    # For each branch preserve its pairwise intersections while emptying
    # the triple intersection. Never put these private candidates in Main.
    substitutions = []
    if len(common) == 1:
        for i, own in enumerate(sets):
            other = [s for j, s in enumerate(sets) if i != j]
            replacement = domain - own - (other[0] & other[1])
            feasible = any(
                all((own - common | {value}) & s for s in other)
                and not ((own - common | {value}) & other[0] & other[1])
                for value in replacement
            )
            substitutions.append(feasible)
    return {
        "profile": JOINT_CANDIDATES,
        "passed": len(common) == 1 and min(pairs) > 1 and all(substitutions),
        "independent_candidate_tasks": len(tasks),
        "candidate_set_sizes": [len(s) for s in sets],
        "pairwise_intersection_sizes": pairs,
        "joint_intersection_size": len(common),
        "all_three_needed_for_unique_selection": len(common) == 1 and min(pairs) > 1,
        "single_membership_substitution_opportunities": sum(substitutions),
        "validation_scope": "structural_only_not_stage4_publication",
    }


def audit_realized_relations(scene):
    """Audit executed clean claim overlap, not shared DAG edges or field names."""
    tasks = {t["task_id"]: t for t in scene["macro_graph"]["tasks"]}
    feedback = {r["task_id"]: r for r in scene["task_feedback"]}
    waves = {tid: i + 1 for i, wave in enumerate(scene["macro_graph"]["reference_waves"])
             for tid in wave}
    origin_by_ref = {
        ref: obs.get("evidence_origin_id")
        for source in scene["world"]["sources"].values()
        for obs in source["observations"] for ref in obs["fact_refs"]
    }
    reference_tasks = [tid for tid, task in tasks.items()
                       if set(task["outputs"]["typed_relation"]) == {"route_key", "entity_0"}
                       and len(task["source_ids"]) == 1]

    def claims(tid):
        sid = tasks[tid]["source_ids"][0]
        grouped = {}
        for row in feedback[tid]["workproduct"]:
            values = row["values"]
            roots = {origin_by_ref.get(ref) for ref in row["source_fact_refs"]
                     if ref.split(":", 1)[0] == sid}
            if roots and None not in roots:
                grouped.setdefault(values["route_key"], []).append((values["entity_0"], roots))
        return grouped

    comparable = []
    for left, right in combinations(reference_tasks, 2):
        if tasks[left]["source_ids"] == tasks[right]["source_ids"]:
            continue
        a, b = claims(left), claims(right)
        matched, contradictions, duplicates = 0, 0, 0
        for key in sorted(a.keys() & b.keys()):
            if len(a[key]) != 1 or len(b[key]) != 1:
                continue
            (av, ar), (bv, br) = a[key][0], b[key][0]
            if ar & br:
                duplicates += 1
            elif av == bv:
                matched += 1
            else:
                contradictions += 1
        comparable.append({
            "tasks": [left, right],
            "claim_subject": "route_key",
            "claim_attribute": "entity_0",
            "independent_agreements": matched,
            "independent_contradictions": contradictions,
            "shared_origin_claims": duplicates,
            "exclusive_claims": [len(a.keys() - b.keys()), len(b.keys() - a.keys())],
            "reference_waves": [waves[left], waves[right]],
        })
    plan = scene["problem_spec"]["macro_plan"]
    requested_overlap = bool(plan["information_requirements"]["requested"]["independent_corroboration"])
    overlap_passed = (not requested_overlap or any(
        r["independent_agreements"] > 0 and min(r["exclusive_claims"]) > 0
        and not r["independent_contradictions"] for r in comparable))
    joint = plan.get("relation_profile") == JOINT_CANDIDATES
    joint_passed = audit_evidence_relations(scene)["passed"] if joint else None
    return {
        "passed": overlap_passed and joint_passed is not False and not any(r["independent_contradictions"] for r in comparable),
        "validation_scope": "private_executed_clean_relations_not_public_witness",
        "claim_overlap_requested": requested_overlap,
        "claim_overlap_pairs": comparable,
        "independent_shared_claims": sum(r["independent_agreements"] for r in comparable),
        "shared_origin_claims": sum(r["shared_origin_claims"] for r in comparable),
        "cross_wave_overlap_pairs": sum(r["reference_waves"][0] != r["reference_waves"][1]
                                       for r in comparable if r["independent_agreements"]),
        "joint_candidate_constraint": joint,
        "joint_candidate_constraint_passed": joint_passed,
    }
