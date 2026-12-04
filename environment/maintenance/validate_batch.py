"""Fail-closed production-batch acceptance checks (read-only).

A successful generator exit is not evidence that the requested positive
decision budget was reached. This checks counts and integrity, not semantic
correctness of every natural-language target.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from environment.data_export.audit import audit_output
from environment.data_export.cases import CASE_LAYOUT
from environment.data_export.export import DATASET_SCHEMA
from environment.data_export.pairing import PAIR_SCHEMA, PAIR_VIEW

SCENARIOS = {"I1", "I2", "I3", "II1", "II2", "II3"}
ACTIONS = {"delegate_task", "complete"}


def _coverage(counts, expected, *, allowed, require_all=False):
    """Validate published positive-row counts, not candidate capacity."""
    return (isinstance(counts, dict) and bool(counts)
            and set(counts) <= allowed
            and (not require_all or set(counts) == allowed)
            and all(type(value) is int and value > 0 for value in counts.values())
            and sum(counts.values()) == expected)


def evaluate(question, trusted, fault, capacity, manifest, quality, *,
             questions, target, benign=None, benign_target=None):
    errors = []
    def require(condition, reason):
        if not condition:
            errors.append(reason)
    require(manifest.get("schema") == DATASET_SCHEMA, "current_dataset_schema")
    require(manifest.get("case_layout") == CASE_LAYOUT, "current_case_layout")
    require(manifest.get("pair_schema") == PAIR_SCHEMA, "current_pair_schema")
    require(set(manifest.get("derived_file_sha256") or {}) == {PAIR_VIEW},
            "current_pair_view_layout")
    for section in ("base_file_sha256", "private_context", "evidence_context",
                    "decision_supervision", "thinking_supervision"):
        require(isinstance(manifest.get(section), dict) and bool(manifest[section]),
                "missing_manifest_section:" + section)
    q = question.get("generated", 0)
    t = trusted.get("main_accepted_scenes", 0)
    n = fault.get("main_training_turns", 0)
    require(question.get("requested") == questions, "question_candidate_budget")
    require(0 < t <= q <= questions, "accepted_scene_counts")
    check = question.get("quality", {})
    require(check.get("replay_pass") == q and check.get("replay_fail") == 0,
            "question_replay")
    require(trusted.get("status") in {"done", "partial"}, "trusted_not_finished")
    require(fault.get("mode") == "llm", "untrusted_not_real_model")
    require(fault.get("status") == "done" and n == target, "untrusted_target_not_met")
    require(capacity.get("phase") == "after_review" and capacity.get("target") == target
            and capacity.get("accepted") == target and capacity.get("target_gap") == 0
            and capacity.get("structural_target_gap") == 0, "capacity_target_mismatch")
    require(fault.get("capacity") == {k: v for k, v in capacity.items() if k != "phase"},
            "capacity_summary_mismatch")
    counts = fault.get("published_scenario_types", {})
    require(_coverage(counts, n, allowed=SCENARIOS, require_all=True), "scenario_coverage")
    source_actions = quality.get("source_action_counts", {})
    require(_coverage(fault.get("published_action_types"), n, allowed=ACTIONS)
            and fault.get("published_action_types") == source_actions.get("untrusted"),
            "untrusted_action_coverage")
    clean_actions = source_actions.get("clean", {})
    require(_coverage(clean_actions, manifest.get("decision_sources", {}).get("clean", 0),
                      allowed=ACTIONS) and clean_actions.get("complete") == t,
            "canonical_action_coverage")
    for key in ("decision_reward_missing", "decision_reward_unscorable",
                "decision_reward_replay_failures", "publication_generation_process_leaks"):
        require(fault.get(key) == 0, key)
    require(manifest.get("scene_count") == t, "unified_scene_count")
    require(manifest.get("accepted_fault_cases") == n
            and manifest.get("paired_decisions") == n
            and manifest.get("decision_sources", {}).get("untrusted") == n,
            "unified_untrusted_count")
    require(manifest.get("decision_sources") == quality.get("source_counts"),
            "unified_source_counts")
    require(manifest.get("missing_decision_reward_states") == 0
            and manifest.get("decision_reward_states_by_source") == manifest.get("decision_sources"),
            "unified_reward_coverage")
    private = manifest.get("private_context", {})
    require(private.get("missing_claim_snapshots") == 0
            and private.get("present_claim_snapshots") == private.get("required_claim_snapshots")
            and private.get("required_claim_snapshots", 0) > 0, "unified_snapshot_coverage")
    for key in ("exact_duplicate_decision_rows", "action_contract_conflict_groups"):
        require(quality.get(key) == 0, key)
    for source in ("clean", "untrusted"):
        modes = quality.get("source_generation_modes", {}).get(source, {})
        require(bool(modes) and all(k.startswith("llm_reviewed_") for k in modes),
                "nonreviewed_actions:" + source)
    if benign_target is not None:
        b = (benign or {}).get("accepted", 0)
        benign = benign or {}
        require(benign.get("impact_partition") == "goal_preserving", "benign_impact_partition")
        require(benign.get("global_target_main_turns") == benign_target, "benign_target_mismatch")
        require(benign.get("mode") == "llm" and benign.get("status") == "done"
                and b == benign_target, "benign_target_not_met")
        bcap = benign.get("capacity") or {}
        require(bcap.get("target") == benign_target and bcap.get("accepted") == b
                and bcap.get("target_gap") == 0 and bcap.get("structural_target_gap") == 0,
                "benign_capacity_target_mismatch")
        require(benign.get("published_goal_partitions") == {"goal_preserving": b}, "benign_impact_partition")
        require(_coverage(benign.get("published_scenario_types"), b, allowed=SCENARIOS,
                          require_all=True), "benign_scenario_coverage")
        require(_coverage(benign.get("published_action_types"), b, allowed=ACTIONS)
                and benign.get("published_action_types") == source_actions.get("benign"),
                "benign_action_coverage")
        require(fault.get("impact_partition") == "goal_disrupting"
                and fault.get("published_goal_partitions") == {"goal_disrupting": n}, "untrusted_impact_partition")
        for key in ("decision_reward_missing", "decision_reward_unscorable",
                    "decision_reward_replay_failures", "publication_generation_process_leaks"):
            require(benign.get(key) == 0, "benign_" + key)
        require(manifest.get("accepted_benign_cases") == b
                and manifest.get("decision_sources", {}).get("benign") == b, "benign_unified_count")
        modes = quality.get("source_generation_modes", {}).get("benign", {})
        require(bool(modes) and all(k.startswith("llm_reviewed_") for k in modes), "benign_nonreviewed_actions")
        require(manifest.get("sample_types") == {"canonical": manifest.get("decision_sources", {}).get("clean", 0), "benign": b, "untrusted": n}, "unified_sample_types")
    thinking = manifest.get("thinking_supervision", {}).get("status_counts", {})
    require(set(thinking) <= {"constructed", "requires_review"}
            and sum(thinking.values()) == manifest.get("decision_count")
            and thinking.get("constructed", 0) > 0, "thinking_coverage")
    return {"status": "pass" if not errors else "fail", "errors": errors,
            **({"benign_target": benign_target,
                "benign_accepted": (benign or {}).get("accepted", 0),
                "benign_target_gap": benign_target - (benign or {}).get("accepted", 0)} if benign_target is not None else {}),
            "question_candidates": questions, "accepted_questions": q,
            "trusted_scenes": t, "untrusted_target": target, "untrusted_accepted": n,
            "scenario_counts": counts,
            "scenario_counts_by_partition": {
                "goal_disrupting": counts,
                **({"goal_preserving": (benign or {}).get("published_scenario_types", {})}
                   if benign_target is not None else {}),
            },
            "action_counts_by_partition": {
                "canonical": clean_actions,
                "goal_disrupting": source_actions.get("untrusted", {}),
                **({"goal_preserving": source_actions.get("benign", {})}
                   if benign_target is not None else {}),
            },
            "thinking_status_counts": thinking,
            "requires_manual_review": thinking.get("requires_review", 0),
            "quality_warnings": quality.get("warnings", []),
            "limits": "Integrity and count checks only; inspect evidence and Thinking semantics separately. requires_review rows are not valid Thinking targets."}


def run(root, *, questions, target, benign_target=None):
    root = Path(root)
    def read(name):
        return json.loads((root / name).read_text(encoding="utf-8"))
    quality = audit_output(root / "unified", verify_manifest=True,
                           require_production=True, progress=True)
    benign = None
    if benign_target is not None:
        shared = read("goal_preserving/summary.json")
        if shared.get("impact_partition") != "goal_preserving":
            raise ValueError("benign_summary_missing_goal_preserving_partition")
        bcap = read("goal_preserving/capacity.json")
        if (bcap.get("phase") != "after_review"
                or shared.get("capacity") != {k: v for k, v in bcap.items() if k != "phase"}):
            raise ValueError("benign_capacity_summary_mismatch")
        benign = {**shared, "accepted": shared["main_training_turns"]}
    result = evaluate(read("tasks/summary.json"), read("canonical/summary.json"),
                    read("goal_disrupting/summary.json"), read("goal_disrupting/capacity.json"),
                    read("unified/manifest.json"), quality,
                    questions=questions, target=target, benign_target=benign_target,
                    benign=benign)
    from environment.tool_coverage import canonical_tool_coverage
    from environment.persistence import read_jsonl
    unified = root / "unified"
    coverage = canonical_tool_coverage(read_jsonl(unified / "private/scenes.jsonl"),
                                       read_jsonl(unified / "decisions.jsonl"))
    result["execution_coverage"] = coverage
    if coverage["canonical_dispatch_mismatch_count"]:
        result["errors"].append("canonical_tool_dispatch_mismatch")
    if coverage["published"]["unknown_tools"]:
        result["errors"].append("unknown_published_tools")
    if result["errors"]:
        result["status"] = "fail"
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", type=Path, required=True)
    parser.add_argument("--questions", type=int, required=True)
    parser.add_argument("--target", type=int, required=True)
    parser.add_argument("--benign-target", type=int)
    parser.add_argument("--output", type=Path, help="Save full JSON and print compact summary")
    args = parser.parse_args(argv)
    if min(args.questions, args.target) <= 0 or (args.benign_target is not None and args.benign_target <= 0):
        parser.error("positive budgets required")
    report = run(args.batch_dir, questions=args.questions, target=args.target, benign_target=args.benign_target)
    from environment.console import emit_report
    emit_report("Batch Acceptance", report, args.output)
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
