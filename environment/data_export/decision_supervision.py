"""Unsplit full-decision supervision and source-to-action coverage audit.

Preserve every accepted canonical decision, including round 1 and complete.
No counterfactual training selection, new reasoning templates, or tokenization.
A reviewed action reasoning is not an independently collected long CoT.
The separate private audit records eligibility and deterministic limitations.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path
from statistics import median

from environment.persistence import write_json_atomic, write_jsonl_atomic

from environment.evidence_intervention.rewards.decision_reward_state import completion_context_matches
from environment.decision_supervision import (
    action_surface_issues, output_requirements,
)
from environment.task_construction.execution.evidence_tools import (
    registered_o1_tool_names, validate_scene_evidence_tools,
)
from environment.evidence_intervention.orchestration.action_binding import bind_tasks
from .source_io import digest, read_jsonl

SCHEMA = "maestro.orchestration_supervision.v1"
VIEW = "views/orchestration_supervision.jsonl"
REPORT = "decision_supervision_report.json"
COMPACT_LAYOUT = "decision_metadata_v1"


def _index(rows, key):
    out = {}
    for row in rows:
        identity = row[key]
        if identity in out:
            raise ValueError("duplicate_supervision_identity:" + str(identity))
        out[identity] = row
    return out


def _coverage(scenes):
    counters = defaultdict(Counter)
    issues = Counter()
    for scene in scenes:
        spec = scene["problem_spec"]
        graph = scene["macro_graph"]
        counters["contract_versions"][spec.get(
            "evidence_tool_contract_version", "legacy_or_missing")] += 1
        counters["output_requirements"].update(output_requirements(scene))
        # Coverage audits every scene; missing or retired contracts are
        # explicitly reported, not exempted from graph validation.
        issues.update(validate_scene_evidence_tools(scene))
        for role in spec["sources"]:
            counters["modalities"][role["modality"]] += 1
            counters["acquisition_routes"][role.get(
                "acquisition_route", "legacy_or_missing")] += 1
            access = role.get("evidence_access") or {}
            counters["source_contract"]["present" if access else "missing"] += 1
            names = [s["tool"] for s in access.get("tool_steps", [])]
            if not names and access.get("tool"):
                names = [access["tool"]]
            counters["source_tool_steps"].update(names)
            world = scene["world"]["sources"][role["source_id"]]
            for obs in world.get("observations", []):
                counters["facts"]["observation_rows"] += 1
                counters["facts"]["field_values"] += len(obs.get("values", {}))
                counters["facts"]["row_fact_refs"] += len(obs.get("fact_refs", []))
        for task in graph["tasks"]:
            required = task.get("required_tools")
            counters["macro_contract"]["present" if required is not None else "missing"] += 1
            if required is not None:
                counters["macro_required_tools"].update(required)
                counters["macro_tool_combinations"]["+".join(sorted(required)) or "<none>"] += 1
            for step in task["operator_chain"]:
                op = step["op"]
                counters["operators"][op] += 1
                if op in {"scan", "lookup_by_key"}:
                    access = step.get("evidence_acquisition") or {}
                    counters["primitive_acquisition_contract"][
                        "present" if access else "missing"] += 1
                    names = [s["tool"] for s in access.get("tool_steps", [])]
                    if not names and access.get("tool"):
                        names = [access["tool"]]
                    counters["primitive_tool_steps"].update(names)
                if op == "goal_compute":
                    counters["goal_compute_types"][step["goal_operation"]["op"]] += 1
                computation = step.get("computation_execution")
                if computation:
                    counters["primitive_tool_steps"][computation["tool"]] += 1
                    counters["computation_contracts"][computation["kind"]] += 1
    return {k: dict(sorted(v.items())) for k, v in sorted(counters.items())}, dict(sorted(issues.items()))


def build(decisions, labels, scenes):
    scene_index = _index(scenes, "task_id")
    label_index = _index(labels, "decision_id")
    decision_index = _index(decisions, "decision_id")
    if set(label_index) != set(decision_index):
        raise ValueError("supervision_label_coverage_mismatch")
    if set(scene_index) != {row["scene_id"] for row in decisions}:
        raise ValueError("supervision_scene_coverage_mismatch")
    rows, rejected = [], []
    counters = defaultdict(Counter)
    for decision in decisions:
        did = decision["decision_id"]
        label = label_index[did]
        scene = scene_index[decision["scene_id"]]
        action = decision["reference_action"]
        state = label["reward_state"]
        if (label["scene_id"] != decision["scene_id"]
                or label["case_id"] != decision["case_id"]
                or label["reference_action"] != action
                or state["decision_round"] != decision["decision_round"]):
            raise ValueError("supervision_reference_identity_mismatch:" + did)
        issues = action_surface_issues(action)
        if not completion_context_matches(state):
            raise ValueError("supervision_completion_context_mismatch:" + did)
        if state.get("scorable") is not True:
            issues.append("unscorable_state")
        selected = []
        if not issues:
            if action["action"] == "complete":
                if (not state.get("can_complete") or
                        action["params"]["answer"] != state.get("expected_completion_answer")):
                    issues.append("completion_not_state_verified")
            else:
                assignments = action["params"]["tasks"]
                if state.get("can_complete"):
                    issues.append("delegate_when_completion_ready")
                if len(assignments) > state["max_parallel_tasks"]:
                    issues.append("parallel_budget_exceeded")
                binding = bind_tasks(assignments, state)
                if binding["valid"]:
                    selected = binding["selected"]
                else:
                    # Conservative lexical binding can reject valid paraphrases.
                    # Retain these rows for inspection; never silently drop them
                    # or mark them semantically incorrect.
                    issues.append("binding:" + binding["reason"])
        source = decision["source"]
        kind = ("completion" if action["action"] == "complete" else
                "initial_planning" if decision["decision_round"] == 1 else
                "goal_disrupting_decision" if source == "goal_disrupting" else
                "goal_preserving_decision" if source == "goal_preserving" else
                "normal_progression")
        eligible = not issues
        counters["source"][source] += 1
        counters["state_type"][kind] += 1
        counters["action"][action["action"]] += 1
        counters["generation_mode"][decision.get("generation_mode", "unknown")] += 1
        counters["eligible_state_type" if eligible else "review_state_type"][kind] += 1
        counters["review_issues"].update(issues)
        counters[source + "_selected_operations"].update(
            item["operation"] for item in selected)
        for item in selected:
            for scope in (item.get("repair_scope") or {}).get("field_scopes", []):
                counters["repair_field_resolution"][scope["resolution"]] += 1
                counters["repair_fields"][scope["field"]] += 1
                for candidate in scope["direct_acquisition_candidates"]:
                    counters["repair_candidate_tools"].update(candidate["tools"])
        tools = []
        for task in action.get("params", {}).get("tasks", []):
            if isinstance(task, dict) and isinstance(task.get("tools"), list):
                tools.extend(x for x in task["tools"] if isinstance(x, str))
        counters[source + "_action_tools"].update(tools)
        if action["action"] == "complete":
            literal = action["params"]["answer"] in decision["visible_state"]["subtask_history"]
            counters["completion_answer_literal"][str(literal)] += 1
            # The completion validator is state replay, not literal matching.
        if issues:
            rejected.append({"decision_id": did, "issues": issues})
        rows.append({
            "schema": SCHEMA, "decision_id": did,
            "scene_id": decision["scene_id"], "case_id": decision["case_id"],
            "source": source, "decision_round": decision["decision_round"],
            "state_type": kind,
            "generation_mode": decision.get("generation_mode", "unknown"),
            "prompt": deepcopy(decision["prompt"]),
            "reference_action": deepcopy(action),
            "reasoning_source": "original_environment_reference_action",
            "eligible_by_deterministic_checks": eligible,
            "review_issues": issues,
            "operations": sorted({item["operation"] for item in selected}),
            "tool_names": sorted(set(tools)),
        })
    coverage, graph_issues = _coverage(scenes)
    source_stats = {k: dict(sorted(v.items())) for k, v in sorted(counters.items())}
    tool_coverage = {}
    for name in registered_o1_tool_names():
        tool_coverage[name] = {
            "source_steps": coverage.get("source_tool_steps", {}).get(name, 0),
            "primitive_steps": coverage.get("primitive_tool_steps", {}).get(name, 0),
            "macro_tasks": coverage.get("macro_required_tools", {}).get(name, 0),
            "canonical_assignments": source_stats.get("canonical_action_tools", {}).get(name, 0),
            "goal_preserving_assignments": source_stats.get("goal_preserving_action_tools", {}).get(name, 0),
            "goal_disrupting_assignments": source_stats.get("goal_disrupting_action_tools", {}).get(name, 0),
        }
    report = {
        "schema": SCHEMA, "decision_count": len(rows),
        "scene_count": len(scenes),
        "eligible_by_deterministic_checks": len(rows) - len(rejected),
        "requires_review": len(rejected),
        "statistics": source_stats, "graph_statistics": coverage,
        "graph_contract_issues": graph_issues, "tool_coverage": tool_coverage,
        "review_examples": rejected[:30],
        "limits": (
            "Eligibility checks action surface, replay readiness and conservative "
            "goal binding; not independent reasoning correctness or live execution. "
            "All rows retained. No split, sampling, pairing or CoT synthesis."
        ),
    }
    return rows, report


def _inputs(root):
    return (read_jsonl(root / "decisions.jsonl"),
            read_jsonl(root / "private/decision_labels.jsonl"),
            read_jsonl(root / "private/scenes.jsonl"))


def compact_rows(rows):
    """Persist eligibility/identity only; canonical decisions own Prompt and Action."""
    return [{k: v for k, v in row.items() if k not in {"prompt", "reference_action"}}
            for row in rows]


def publish(root: Path, *, manifest: dict) -> dict:
    root = Path(root)
    rows, report = build(*_inputs(root))
    write_jsonl_atomic(root / VIEW, compact_rows(rows))
    write_json_atomic(root / REPORT, report, trailing_newline=True)
    manifest["decision_supervision"] = {
        "schema": SCHEMA, "decision_count": len(rows), "layout": COMPACT_LAYOUT,
        "file_sha256": {name: digest(root / name) for name in (VIEW, REPORT)},
    }
    return report


def verify(root: Path, manifest: dict) -> None:
    root = Path(root)
    meta = manifest["decision_supervision"]
    if meta.get("schema") != SCHEMA or set(meta.get("file_sha256", {})) != {VIEW, REPORT}:
        raise ValueError("decision_supervision_manifest_invalid")
    for name, expected in meta["file_sha256"].items():
        if digest(root / name) != expected:
            raise ValueError("decision_supervision_checksum_changed:" + name)
    rows, report = build(*_inputs(root))
    layout = meta.get("layout")
    if layout != COMPACT_LAYOUT:
        raise ValueError("decision_supervision_unknown_layout")
    expected = compact_rows(rows)
    if (expected != read_jsonl(root / VIEW)
            or len(rows) != meta["decision_count"]
            or report != json.loads((root / REPORT).read_text(encoding="utf-8"))):
        raise ValueError("decision_supervision_view_drift")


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
    """Read-only scheduling coverage and reasoning-surface diagnostics."""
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
    from .audit import audit_output
    parser = argparse.ArgumentParser(description="Read-only decision supervision and scheduling coverage audit")
    parser.add_argument("--output-dir", type=Path, required=True)
    from environment.console import add_report_output, emit_report
    add_report_output(parser)
    args = parser.parse_args(argv)
    audit_output(args.output_dir, verify_manifest=True)
    emit_report("Supervision Quality", summarize(*_inputs(args.output_dir)), args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
