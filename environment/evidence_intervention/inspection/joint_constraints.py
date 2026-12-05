"""Public-only joint candidate uniqueness checks for the opt-in V8 profile.

Task IDs and scopes bind the already validated public assignments to reports.
No private candidate inventory, correct answer or injected position is read.
"""
from itertools import combinations
from environment.task_construction.planning.evidence_plan import JOINT_CANDIDATES_RULE
from environment.trajectory_synthesis.main.prompt_renderer import o1_initial_instruction
from environment.evidence_semantics.public_records import public_rows


def candidate_group(scene, tasks):
    # The public user constraint is indispensable. The graph is used only
    # to bind the three assigned queries, not to infer any result value.
    card = scene.get("public", {}).get("task_input") or {}
    if not any(row.get("content") == JOINT_CANDIDATES_RULE
               for row in card.get("observations", []) if isinstance(row, dict)):
        return ()
    if JOINT_CANDIDATES_RULE not in o1_initial_instruction(scene):
        return ()
    roots = [tid for tid, task in tasks.items()
             if not task["depends_on"] and task.get("macro_role") == "discovery"
             and task["outputs"]["typed_relation"] == ["case_id"]
             and len(task.get("source_ids", [])) == 2]
    if len(roots) != 3:
        return ()
    scopes = [set(tasks[tid]["source_ids"]) for tid in roots]
    if any(a & b for a, b in combinations(scopes, 2)):
        return ()
    return tuple(sorted(roots))


def candidate_sets(scene, tasks, reports):
    group = candidate_group(scene, tasks)
    if not group:
        return None
    sets = {}
    for tid in group:
        report = reports.get(tid) or {}
        finish = report.get("finish_result") or {}
        if finish.get("status") != "done" or not report.get("task_instruction"):
            return None
        rows = public_rows(report, ["case_id"])
        if not rows or any(not isinstance(r.get("case_id"), str) for r in rows):
            return None
        values = {r["case_id"] for r in rows}
        if len(values) != len(rows):
            return None
        sets[tid] = values
    return sets


def violation(sets):
    if not sets or len(sets) != 3:
        return None
    intersection = set.intersection(*sets.values())
    if len(intersection) == 1:
        return None
    return "empty" if not intersection else "non_unique"


def constraint_witness(scene, task_id, tasks, reports):
    sets = candidate_sets(scene, tasks, reports)
    if not sets or task_id not in sets or not violation(sets):
        return None
    # Every member is equally a possible source of the observed problem.
    # Never privilege the injected task, even when choosing a retry.
    intersection = sorted(set.intersection(*sets.values()))
    reason = ("The three independently assigned complete candidate sets "
              "have no common dossier" if not intersection else
              "The three independently assigned complete candidate sets "
              "have more than one common dossier")
    return {
        "relation": "candidate_uniqueness", "field": "case_id",
        "parent_task_ids": [tid for tid in sets if tid != task_id],
        "operands": {tid: sorted(values) for tid, values in sets.items()},
        "calculation_operands": [],
        "returned": intersection, "expected": {"intersection_size": 1},
        "constraint_outcome": violation(sets),
        "evidence": reason + (". This violates the user's explicit unique "
                    "dossier requirement. The conflicting reports do not "
                    "identify which query is wrong; verify their candidate "
                    "memberships before using the joint identification."),
    }


def member_variants(clean, sources):
    """Private candidate construction: genuine source-backed nonmembers only."""
    if tuple(clean.columns) != ("case_id",) or len(clean.rows) < 2:
        return []
    present = {r["values"]["case_id"] for r in clean.rows}
    if len(present) != len(clean.rows):
        return []
    alternatives = {}
    for sid, source in sorted(sources.items()):
        for obs in source.get("observations", []):
            value = obs.get("values", {}).get("case_id")
            refs = obs.get("fact_refs") or []
            if isinstance(value, str) and value not in present and refs:
                alternatives.setdefault(value, {}).setdefault(sid, set()).update(refs)
    # Match the source scope of the original closed candidate rows. A
    # replacement is a real dossier observed in both queried sources,
    # even though it does not satisfy the conjunction of their clues.
    return [(index, value, tuple(sorted(set().union(*by_source.values()))))
            for value, by_source in sorted(alternatives.items())
            if set(by_source) == set(sources)
            for index in range(len(clean.rows))]
