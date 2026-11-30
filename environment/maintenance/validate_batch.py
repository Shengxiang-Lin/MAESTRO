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


def evaluate(question, trusted, fault, capacity, manifest, quality, *,
             questions, target):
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
    require(set(counts) == SCENARIOS and all(v > 0 for v in counts.values())
            and sum(counts.values()) == n, "scenario_coverage")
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
    thinking = manifest.get("thinking_supervision", {}).get("status_counts", {})
    require(set(thinking) <= {"constructed", "requires_review"}
            and sum(thinking.values()) == manifest.get("decision_count")
            and thinking.get("constructed", 0) > 0, "thinking_coverage")
    return {"status": "pass" if not errors else "fail", "errors": errors,
            "question_candidates": questions, "accepted_questions": q,
            "trusted_scenes": t, "untrusted_target": target, "untrusted_accepted": n,
            "scenario_counts": counts, "thinking_status_counts": thinking,
            "requires_manual_review": thinking.get("requires_review", 0),
            "quality_warnings": quality.get("warnings", []),
            "limits": "Integrity and count checks only; inspect evidence and Thinking semantics separately. requires_review rows are not valid Thinking targets."}


def run(root, *, questions, target):
    root = Path(root)
    def read(name):
        return json.loads((root / name).read_text(encoding="utf-8"))
    quality = audit_output(root / "unified", verify_manifest=True,
                           require_production=True, progress=True)
    return evaluate(read("question/summary.json"), read("trusted/summary.json"),
                    read("untrusted/summary.json"), read("untrusted/capacity.json"),
                    read("unified/manifest.json"), quality,
                    questions=questions, target=target)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", type=Path, required=True)
    parser.add_argument("--questions", type=int, required=True)
    parser.add_argument("--target", type=int, required=True)
    args = parser.parse_args(argv)
    if min(args.questions, args.target) <= 0:
        parser.error("positive budgets required")
    report = run(args.batch_dir, questions=args.questions, target=args.target)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
