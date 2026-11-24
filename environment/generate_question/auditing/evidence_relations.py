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
