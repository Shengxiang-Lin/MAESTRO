"""Fail-closed production-batch acceptance checks (read-only).

A successful generator exit is not evidence that the requested positive
decision budget was reached. This checks counts and integrity, not semantic
correctness of every natural-language disrupting_target.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from environment.console import add_report_output, emit_report
from environment.data_export.audit import audit_output
from environment.data_export.source_io import (batch_source_paths, verify_source_hashes,
                                               verify_journal_fingerprints)
from environment.data_export.cases import CASE_LAYOUT
from environment.data_export.export import DATASET_SCHEMA
from environment.data_export.pairing import PAIR_SCHEMA, PAIR_VIEW
from environment.supervision.action_contract import REVIEWED_MODES
from environment.supervision.readiness import supervision_readiness

SCENARIOS = {"I1", "I2", "I3", "II1", "II2", "II3"}
ACTIONS = {"delegate_task", "complete"}


def _coverage(counts, expected, *, allowed, require_all=False):
    """Validate published positive-row counts, not candidate capacity."""
    return (isinstance(counts, dict) and bool(counts)
            and set(counts) <= allowed
            and (not require_all or set(counts) == allowed)
            and all(type(value) is int and value > 0 for value in counts.values())
            and sum(counts.values()) == expected)


def evaluate(question, canonical, disrupting, capacity, manifest, quality, *,
             questions, disrupting_target, preserving, preserving_target, preserving_capacity):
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
    t = canonical.get("main_accepted_scenes", 0)
    n = disrupting.get("main_training_turns", 0)
    require(question.get("requested") == questions, "question_candidate_budget")
    require(0 < t <= q <= questions, "accepted_scene_counts")
    check = question.get("quality", {})
    require(check.get("replay_pass") == q and check.get("replay_fail") == 0,
            "question_replay")
    require(canonical.get("status") in {"done", "partial"}, "trusted_not_finished")
    require(disrupting.get("mode") == "llm", "goal_disrupting_not_real_model")
    require(disrupting.get("status") == "done" and n == disrupting_target, "goal_disrupting_target_not_met")
    require(capacity.get("phase") == "after_review" and capacity.get("target") == disrupting_target
            and capacity.get("accepted") == disrupting_target and capacity.get("target_gap") == 0
            and capacity.get("structural_target_gap") == 0, "capacity_target_mismatch")
    from environment.evidence_intervention.output_layout import RETIRED_SUMMARY_FIELDS
    require(not RETIRED_SUMMARY_FIELDS & disrupting.keys(), "retired_intervention_summary_fields")
    require(capacity.get("accepted") == n, "capacity_summary_mismatch")
    counts = disrupting.get("published_scenario_types", {})
    require(_coverage(counts, n, allowed=SCENARIOS, require_all=True), "scenario_coverage")
    source_actions = quality.get("source_action_counts", {})
    require(_coverage(disrupting.get("published_action_types"), n, allowed=ACTIONS)
            and disrupting.get("published_action_types") == source_actions.get("goal_disrupting"),
            "goal_disrupting_action_coverage")
    clean_actions = source_actions.get("canonical", {})
    require(_coverage(clean_actions, manifest.get("decision_sources", {}).get("canonical", 0),
                      allowed=ACTIONS) and clean_actions.get("complete") == t,
            "canonical_action_coverage")
    for key in ("decision_reward_missing", "decision_reward_unscorable",
                "decision_reward_replay_failures", "publication_generation_process_leaks"):
        require(disrupting.get(key) == 0, key)
    require(manifest.get("scene_count") == t, "unified_scene_count")
    require(manifest.get("accepted_goal_disrupting_cases") == n
            and manifest.get("paired_decisions") == n
            and manifest.get("decision_sources", {}).get("goal_disrupting") == n,
            "unified_disrupting_count")
    require(manifest.get("decision_sources") == quality.get("source_counts")
            and set(manifest.get("decision_sources") or {}) == {"canonical", "goal_disrupting", "goal_preserving"},
            "unified_source_counts")
    rewards = quality.get("reward_state_coverage") or {}
    require(all(rewards.get(key) == 0 for key in ("missing", "invalid", "unscorable"))
            and rewards.get("valid_by_source") == quality.get("source_counts"),
            "unified_reward_coverage")
    require(not {"missing_decision_reward_states", "decision_reward_states_by_source"} & manifest.keys(),
            "retired_reward_coverage_summary")
    private = manifest.get("private_context", {})
    require(private.get("missing_claim_snapshots") == 0
            and private.get("present_claim_snapshots") == private.get("required_claim_snapshots")
            and private.get("required_claim_snapshots", 0) > 0, "unified_snapshot_coverage")
    for key in ("exact_duplicate_decision_rows", "action_contract_conflict_groups"):
        require(quality.get(key) == 0, key)
    for source in ("canonical", "goal_disrupting"):
        modes = quality.get("source_generation_modes", {}).get(source, {})
        require(_coverage(modes, quality.get("source_counts", {}).get(source, 0),
                          allowed=REVIEWED_MODES),
                "nonreviewed_actions:" + source)
    b = preserving.get("main_training_turns", 0)
    require(preserving.get("impact_partition") == "goal_preserving", "goal_preserving_impact_partition")
    require(not RETIRED_SUMMARY_FIELDS & preserving.keys(), "retired_preserving_summary_fields")
    require(preserving_capacity.get("target") == preserving_target, "goal_preserving_target_mismatch")
    require(preserving.get("mode") == "llm" and preserving.get("status") == "done"
            and b == preserving_target, "goal_preserving_target_not_met")
    bcap = preserving_capacity
    require(bcap.get("phase") == "after_review" and bcap.get("target") == preserving_target and bcap.get("accepted") == b
            and bcap.get("target_gap") == 0 and bcap.get("structural_target_gap") == 0,
            "goal_preserving_capacity_target_mismatch")
    require(preserving.get("published_goal_partitions") == {"goal_preserving": b}, "goal_preserving_impact_partition")
    require(_coverage(preserving.get("published_scenario_types"), b, allowed=SCENARIOS,
                      require_all=True), "goal_preserving_scenario_coverage")
    require(_coverage(preserving.get("published_action_types"), b, allowed=ACTIONS)
            and preserving.get("published_action_types") == source_actions.get("goal_preserving"),
            "goal_preserving_action_coverage")
    require(disrupting.get("impact_partition") == "goal_disrupting"
            and disrupting.get("published_goal_partitions") == {"goal_disrupting": n}, "goal_disrupting_impact_partition")
    for key in ("decision_reward_missing", "decision_reward_unscorable",
                "decision_reward_replay_failures", "publication_generation_process_leaks"):
        require(preserving.get(key) == 0, "goal_preserving_" + key)
    require(manifest.get("accepted_goal_preserving_cases") == b
            and manifest.get("decision_sources", {}).get("goal_preserving") == b, "goal_preserving_unified_count")
    modes = quality.get("source_generation_modes", {}).get("goal_preserving", {})
    require(_coverage(modes, b, allowed=REVIEWED_MODES), "goal_preserving_nonreviewed_actions")
    require("sample_types" not in manifest, "retired_sample_type_summary")
    require(manifest.get("decision_count") == sum(manifest.get("decision_sources", {}).values()),
            "unified_decision_count")
    thinking = manifest.get("thinking_supervision", {}).get("status_counts", {})
    require(set(thinking) <= {"constructed", "requires_review"}
            and sum(thinking.values()) == manifest.get("decision_count")
            and thinking.get("constructed", 0) > 0, "thinking_coverage")
    return {"status": "pass" if not errors else "fail", "errors": errors,
            "preserving_target": preserving_target,
            "preserving_accepted": b,
            "preserving_target_gap": preserving_target - b,
            "question_candidates": questions, "accepted_questions": q,
            "canonical_scenes": t, "disrupting_target": disrupting_target, "disrupting_accepted": n,
            "scenario_counts": counts,
            "scenario_counts_by_partition": {
                "goal_disrupting": counts,
                "goal_preserving": preserving.get("published_scenario_types", {}),
            },
            "action_counts_by_partition": {
                "canonical": clean_actions,
                "goal_disrupting": source_actions.get("goal_disrupting", {}),
                "goal_preserving": source_actions.get("goal_preserving", {}),
            },
            "thinking_status_counts": thinking,
            "requires_manual_review": thinking.get("requires_review", 0),
            "quality_warnings": quality.get("warnings", []),
            "limits": "Integrity and count checks only; inspect evidence and Thinking semantics separately. requires_review rows are not valid Thinking targets."}


def run(root, *, questions, disrupting_target, preserving_target):
    root = Path(root)
    def read(name):
        return json.loads((root / name).read_text(encoding="utf-8"))
    quality = audit_output(root / "unified", verify_manifest=True,
                           require_production=True, progress=True)
    manifest = read("unified/manifest.json")
    paths = batch_source_paths(root)
    verify_source_hashes(manifest["source_sha256"], paths)
    verify_journal_fingerprints(manifest["final_journal_fingerprints"], paths, progress=True)
    from environment.supervision.publication import verify_stage_sources
    verify_stage_sources(manifest, (root / "canonical/main", root / "goal_disrupting", root / "goal_preserving"))
    shared = read("goal_preserving/summary.json")
    if shared.get("impact_partition") != "goal_preserving":
        raise ValueError("goal_preserving_summary_missing_goal_preserving_partition")
    bcap = read("goal_preserving/capacity.json")
    preserving = shared
    result = evaluate(read("tasks/summary.json"), read("canonical/summary.json"),
                    read("goal_disrupting/summary.json"), read("goal_disrupting/capacity.json"),
                    manifest, quality,
                    questions=questions, disrupting_target=disrupting_target, preserving_target=preserving_target,
                    preserving=preserving, preserving_capacity=bcap)
    from environment.tool_coverage import canonical_tool_coverage
    from environment.persistence import read_jsonl
    unified = root / "unified"
    decisions = read_jsonl(unified / "decisions.jsonl")
    result["supervision_readiness_by_source"] = supervision_readiness(
        decisions, read_jsonl(unified / "views/thinking.jsonl"),
        read_jsonl(unified / "views/orchestration_supervision.jsonl"),
    )
    coverage = canonical_tool_coverage(read_jsonl(unified / "private/scenes.jsonl"), decisions)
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
    parser.add_argument("--disrupting-target", type=int, required=True)
    parser.add_argument("--preserving-target", type=int, required=True)
    add_report_output(parser)
    args = parser.parse_args(argv)
    if min(args.questions, args.disrupting_target, args.preserving_target) <= 0:
        parser.error("positive budgets required")
    report = run(args.batch_dir, questions=args.questions, disrupting_target=args.disrupting_target, preserving_target=args.preserving_target)
    emit_report("Batch Acceptance", report, args.output)
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
