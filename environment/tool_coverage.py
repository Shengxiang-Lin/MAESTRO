"""Actual assignment coverage, separate from tool availability in prompts."""
from collections import Counter, defaultdict

from environment.task_construction.execution.evidence_tools import registered_o1_tool_names


def action_tool_sets(action):
    if action.get("action") != "delegate_task":
        return []
    return [set(task.get("tools", [])) for task in action["params"]["tasks"]]


def decision_tools(action):
    return set().union(*action_tool_sets(action))


def counts_by_tool(actions):
    known = sorted(registered_o1_tool_names())
    tasks, decisions, combinations = Counter(), Counter(), Counter()
    n, delegates, task_count = 0, 0, 0
    for action in actions:
        n += 1
        sets = action_tool_sets(action)
        delegates += int(action.get("action") == "delegate_task")
        task_count += len(sets)
        for tools in sets:
            tasks.update(tools)
            combinations["+".join(sorted(tools)) or "none"] += 1
        decisions.update(set().union(*sets))
    return {"decisions": n, "delegate_decisions": delegates, "delegated_tasks": task_count,
            "assignments_by_tool": {k: tasks[k] for k in sorted(set(known) | set(tasks))},
            "decisions_by_tool": {k: decisions[k] for k in sorted(set(known) | set(decisions))},
            "tool_combinations": dict(sorted(combinations.items())),
            "missing_registered_tools": [k for k in known if not tasks[k]],
            "unknown_tools": sorted(set(tasks) - set(known))}


def row_tool_coverage(rows, *, action_key):
    rows = list(rows)
    result = counts_by_tool(r[action_key] for r in rows)
    for field in ("source", "state_type", "scenario"):
        groups = defaultdict(list)
        for row in rows:
            if field in row:
                groups[row[field] or "none"].append(row[action_key])
        if groups:
            result["by_" + field] = {key: counts_by_tool(values)
                                     for key, values in sorted(groups.items())}
    return result


def canonical_tool_coverage(scenes, decisions):
    """Check the frozen clean teacher, not intervention alternative routes."""
    planned, actual = defaultdict(Counter), defaultdict(Counter)
    scene_counts = Counter()
    for scene in scenes:
        sid = scene["task_id"]
        for task in scene["macro_graph"]["tasks"]:
            planned[sid].update(set(task.get("required_tools", [])))
        scene_counts.update(planned[sid].keys())
    for row in decisions:
        if row["source"] == "canonical":
            for tools in action_tool_sets(row["reference_action"]):
                actual[row["scene_id"]].update(tools)
    differences = []
    for sid in sorted(set(planned) | set(actual)):
        if planned[sid] != actual[sid]:
            differences.append({"scene_id": sid, "missing": dict(planned[sid] - actual[sid]),
                                "extra": dict(actual[sid] - planned[sid])})
    totals = Counter()
    for counts in planned.values():
        totals.update(counts)
    known = sorted(registered_o1_tool_names())
    return {"planned_macro_assignments": {k: totals[k] for k in sorted(set(known) | set(totals))},
            "scenes_by_planned_tool": {k: scene_counts[k] for k in known},
            "canonical_dispatch_mismatch_count": len(differences),
            "canonical_dispatch_mismatches": differences,
            "published": row_tool_coverage(decisions, action_key="reference_action")}
