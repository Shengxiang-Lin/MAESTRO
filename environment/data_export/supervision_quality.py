"""Read-only audit of scheduling and supervision coverage.

This is diagnostic, not a semantic judge. No sampling, label mutation,
new execution, or LLM calls are performed.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from statistics import median
from pathlib import Path

from .audit import audit_output
from .decision_supervision import _inputs, build
from environment.evidence_intervention.orchestration.action_binding import bind_tasks


def maximum_legal_width(options, cap):
    """Exact independent batch width, capped at the configured budget."""
    ids = [item["task_id"] for item in options]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate_actionable_task")
    descendants = {item["task_id"]: set(item.get("descendants", [])) for item in options}
    best = 0
    def visit(start, selected):
        nonlocal best
        best = max(best, len(selected))
        if best == cap or len(selected) + len(ids) - start <= best:
            return
        for i in range(start, len(ids)):
            tid = ids[i]
            if all(tid not in descendants[x] and x not in descendants[tid]
                   for x in selected):
                visit(i + 1, selected + [tid])
                if best == cap:
                    return
    if cap > 0:
        visit(0, [])
    return best


def summarize(decisions, labels, scenes):
    rows, base = build(decisions, labels, scenes)
    label_by_id = {item["decision_id"]: item for item in labels}
    c = defaultdict(Counter)
    reasons = defaultdict(Counter)
    lengths = defaultdict(list)
    for scene in scenes:
        graph = scene["macro_graph"]
        tasks = graph["tasks"]
        waves = graph.get("reference_waves") or []
        c["graph_task_count"][len(tasks)] += 1
        c["graph_reference_rounds"][len(waves)] += 1
        c["graph_reference_max_batch_width"][max(map(len, waves), default=0)] += 1
        if "critical_path_depth" in graph:
            c["graph_critical_path"][graph["critical_path_depth"]] += 1
        children = Counter(parent for t in tasks for parent in t["depends_on"])
        for task in tasks:
            c["graph_in_degree"][len(task["depends_on"])] += 1
            c["graph_out_degree"][children[task["task_id"]]] += 1
    for row in rows:
        source = row["source"]
        kind = row["state_type"]
        c[source + "_rounds"][row["decision_round"]] += 1
        c[source + "_state_types"][kind] += 1
        c[source + "_eligible_state_types" if row["eligible_by_deterministic_checks"]
          else source + "_review_state_types"][kind] += 1
        reason = row["reference_action"]["reasoning"]
        normalized = " ".join(reason.casefold().split())
        reasons[source][normalized] += 1
        lengths[source].append(len(reason.split()))
        state = label_by_id[row["decision_id"]]["reward_state"]
        action = row["reference_action"]
        if action["action"] == "complete":
            c[source + "_completion"]["state_verified" if row["eligible_by_deterministic_checks"]
                                      else "review"] += 1
            continue
        tasks = action["params"]["tasks"]
        c[source + "_batch_width"][len(tasks)] += 1
        options = state.get("actionable", [])
        width = maximum_legal_width(options, state["max_parallel_tasks"])
        c[source + "_max_legal_width"][width] += 1
        if row["eligible_by_deterministic_checks"]:
            c[source + "_parallel_utilization"][
                "full_width" if len(tasks) == width else
                "single_when_parallel_legal" if len(tasks) == 1 and width > 1 else
                "below_width" if len(tasks) < width else "above_width"
            ] += 1
            binding = bind_tasks(tasks, state)
            for opt in binding["selected"]:
                expected = set(opt["tools"])
                # Use per-slot binding order, as defined by bind_tasks.
                c[source + "_selected_goal_tool_count"][len(expected)] += 1
    return {
        "decision_count": len(rows), "scene_count": len(scenes),
        "statistics": {k: dict(sorted(v.items())) for k, v in sorted(c.items())},
        "reasoning_surface": {source: {
            "count": len(words), "median_words": median(words),
            "max_words": max(words), "unique_normalized": len(reasons[source]),
            "most_frequent_count": max(reasons[source].values()),
        } for source, words in lengths.items()},
        "supervision_report": base,
        "limits": "Legal width is structural, not a claim that maximal parallelism is always optimal. Text diversity is not semantic quality.",
    }


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    from environment.console import add_report_output, emit_report
    add_report_output(parser)
    args = parser.parse_args(argv)
    audit_output(args.output_dir, verify_manifest=True)
    emit_report("Supervision Quality", summarize(*_inputs(args.output_dir)), args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
