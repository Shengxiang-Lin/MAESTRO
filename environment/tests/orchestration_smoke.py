"""Small reproducible three-source orchestration pilot (no LLM endpoint).

Uses synthetic Task Plan fixtures, the real Macro Oracle and public Finish
Results. Canonical and both intervention banks use template-language mode so
CI can check evidence/decision contracts without API credentials.
This is NOT an LLM Author/Critic acceptance experiment.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from environment.tests.task_fixtures import canonical_fixture, canonical_reviewed_rows
from environment.trajectory_synthesis.main.trajectory_builder import build_canonical_episode
from environment.evidence_intervention.generate_interventions import generate_interventions
from environment.data_export.export import export_dataset
from environment.data_export.source_io import (digest, source_paths, verify_source_hashes,
                                               verify_journal_fingerprints)
from environment.generation_manifest import source_fingerprints
from environment.evidence_semantics.policy import CANONICAL_EPISODE_FORMAT, SEMANTICS_VERSION


# Exercise both production evidence relation profiles. Graded replay
# fixtures omit the native contextual handoffs used by goal invariance.
CASES = ((0, "mixed_access"), (1, "joint_candidates"),
         (2, "mixed_access"), (3, "joint_candidates"))


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(
        encoding="utf-8").splitlines() if line.strip()]


def run_pilot(output_dir: Path, *, count: int = 4,
              feedback_rounds: int | None = None) -> dict:
    if count not in range(1, len(CASES) + 1):
        raise ValueError("orchestration_smoke_scene_count_out_of_range")
    if feedback_rounds is not None and feedback_rounds not in range(1, 17):
        raise ValueError("orchestration_smoke_round_cap_out_of_range")
    output_dir.mkdir(parents=True, exist_ok=True)
    scenes, reports, episodes, turns = [], [], [], []
    workload = []
    for index, relation_profile in CASES[:count]:
        scene = canonical_fixture(index, None, relation_profile=relation_profile)
        plan = scene["problem_spec"]["macro_plan"]
        if (not plan.get("macro_task_range")
                or plan.get("delivery_policy") != "relational_source_context"
                or plan.get("claim_policy") != "compact_claims_v1"):
            raise RuntimeError("orchestration_smoke_requires_production_scene")
        current_reports = canonical_reviewed_rows(scene)
        for delivered in current_reports:
            delivered["report_authoring"]["mode"] = "pilot_deterministic_not_llm_reviewed"
        clean, clean_turns, _audit, status = build_canonical_episode(
            scene, current_reports, max_attempts=16,
        )
        if clean is None or status.get("status") != "accepted":
            raise RuntimeError("orchestration_smoke_clean_rejected:" + repr(status))
        scenes.append(scene)
        reports.extend(current_reports)
        episodes.append(clean)
        turns.extend(clean_turns)
        workload.append({
            "task_id": scene["task_id"], "relation_profile": relation_profile,
            "macro_task_range": plan["macro_task_range"],
            "macros": len(current_reports),
            "sources": len(scene["world"]["sources"]),
            "clean_rounds": len(clean["trajectory"]),
            "clean_delegated_batches": sum(
                row["action"] == "delegate_task" for row in clean["trajectory"]
            ),
            "clean_reference_id": clean["clean_reference_id"],
        })

    _write_jsonl(output_dir / "scenes.jsonl", scenes)
    _write_jsonl(output_dir / "canonical" / "subagent" / "subtasks.jsonl", reports)
    _write_jsonl(output_dir / "canonical" / "main" / "episodes.jsonl", episodes)
    _write_jsonl(output_dir / "canonical" / "main" / "main_turns.jsonl", turns)
    _write_jsonl(output_dir / "canonical" / "main" / "accepted_scenes.jsonl", scenes)
    # These frozen offline fixtures are generated directly through
    # build_canonical_episode rather than the Canonical CLI. Supply the matching
    # source manifest required by the canonical exporter, including
    # its scene digest and exact O1 prompt settings.
    (output_dir / "canonical" / "main" / "manifest.json").write_text(
        json.dumps({
            "scenes_sha256": digest(output_dir / "scenes.jsonl"),
            "episode_format": CANONICAL_EPISODE_FORMAT,
            "evidence_semantics_version": SEMANTICS_VERSION,
            "source_code_sha256": source_fingerprints("canonical"),
            "reports_sha256": digest(output_dir / "canonical/subagent/subtasks.jsonl"),
            "max_attempts": 16,
            "sub_model": "qwen3-8b",
            "model_alias": "model_1",
        }, sort_keys=True),
        encoding="utf-8",
    )

    def generate_bank(partition):
        return generate_interventions(
            scenes_path=output_dir / "canonical" / "main" / "accepted_scenes.jsonl",
            reports_path=output_dir / "canonical" / "subagent" / "subtasks.jsonl",
            canonical_episodes_path=output_dir / "canonical" / "main" / "episodes.jsonl",
            output_dir=output_dir / partition,
            max_scenes=count, branches_per_scene=feedback_rounds,
            round_sampling_strategy="evidence_aware",
            seed=17,
            perturbation_operations=["omission", "substitution", "misbinding",
                                     "misderivation", "distortion"],
            # By default inspect every received batch, including the terminal
            # decision. Bound review work to one selected candidate per wave.
            max_candidates_per_round=None,
            max_distractors_per_fault=1,
            max_selected_per_round=1,
            max_rounds=16, max_retries=1, max_parallel_tasks=4,
            workers=2, no_progress=True, overwrite=True, diagnostics=True,
            main_mode="template", report_mode="template", impact_partition=partition,
        )
    untrusted = generate_bank("goal_disrupting")
    preserving = generate_bank("goal_preserving")
    from environment.evidence_intervention.output_layout import RETIRED_SUMMARY_FIELDS
    preserving_capacity = json.loads((output_dir / "goal_preserving/capacity.json").read_text())
    disrupting_capacity = json.loads((output_dir / "goal_disrupting/capacity.json").read_text())
    for summary, capacity in ((preserving, preserving_capacity), (untrusted, disrupting_capacity)):
        if (RETIRED_SUMMARY_FIELDS & summary.keys() or capacity["phase"] != "after_review"
                or capacity["accepted"] != summary["main_training_turns"]):
            raise RuntimeError("orchestration_smoke_capacity_summary_mismatch")
    for bank, summary in (("goal_disrupting", untrusted), ("goal_preserving", preserving)):
        root = output_dir / bank
        audit_path = root / "private/diagnostics/fault_alignment.jsonl"
        if (root / "private/fault_alignment.jsonl").exists() or summary["private_fault_alignment"] != str(audit_path):
            raise RuntimeError("orchestration_smoke_fault_alignment_layout:" + bank)
        journals = [json.loads(path.read_text()) for path in sorted((root / "journal").glob("*.json"))]
        expected_audits = [entry["private_audit"] for entry in journals
                           if entry.get("private_audit") is not None and entry["status"] != "not_selected_for_language_review"]
        if (_read_jsonl(audit_path) != expected_audits or summary["decision_reward_replay_failures"] !=
                sum(bool(audit.get("decision_reward_replay_error")) for audit in expected_audits)):
            raise RuntimeError("orchestration_smoke_fault_alignment_drift:" + bank)
    prefix_checks = _read_jsonl(
        output_dir / "goal_disrupting" / "private" / "diagnostics" / "trusted_prefix_checks.jsonl"
    )
    if len(prefix_checks) != count or any(
        row.get("status") != "accepted"
        or row.get("source") != "validated_trusted_clean_reference"
        for row in prefix_checks
    ):
        raise RuntimeError("orchestration_smoke_trusted_reference_not_reused")

    pairs = _read_jsonl(
        output_dir / "goal_disrupting" / "private" / "diagnostics" / "paired_trajectories.jsonl"
    )
    known = {item["task_id"]: item["clean_reference_id"]
             for item in episodes}
    if len(pairs) != untrusted["completed_branches"] or any(
        pair.get("clean_reference_id") != known[pair["scene_task_id"]]
        for pair in pairs
    ):
        raise RuntimeError("orchestration_smoke_pairing_identity_mismatch")

    public = _read_jsonl(output_dir / "goal_disrupting" / "episodes.jsonl")
    if any(e.get("clean_reference_id") != known[e["task_id"]]
           for e in public):
        raise RuntimeError("orchestration_smoke_public_episode_reference_mismatch")
    if (untrusted["decision_unit"] != "single_turn"
            or not public
            or len(public) != untrusted["main_training_turns"]
            or any(e.get("format") != "maestro_untrusted_single_turn.v1"
                   for e in public)
            or untrusted["published_single_turn_trusted_prior_history"].get(
                "preserved", 0
            ) != len(public)):
        raise RuntimeError("orchestration_smoke_single_turn_contract_failed")

    from environment.trajectory_synthesis.main.thinking import publish_thinking as publish_trusted_thinking
    from environment.evidence_intervention.orchestration.thinking import publish_thinking as publish_untrusted_thinking
    trusted_thinking = publish_trusted_thinking(
        output_dir / "scenes.jsonl", output_dir / "canonical" / "subagent" / "subtasks.jsonl",
        output_dir / "canonical" / "main", progress=False,
    )
    untrusted_thinking = publish_untrusted_thinking(
        output_dir / "canonical" / "main" / "accepted_scenes.jsonl", output_dir / "goal_disrupting",
        partition="goal_disrupting", progress=False,
    )
    benign_public = _read_jsonl(output_dir / "goal_preserving" / "episodes.jsonl")
    for bank in ("goal_preserving", "goal_disrupting"):
        bank_turns = _read_jsonl(output_dir / bank / "main_turns.jsonl")
        claims = _read_jsonl(output_dir / bank / "private/claim_state_supervision.jsonl")
        expected = {(row["round_sample_id"], row["round"]) for row in bank_turns if row["round"] > 1}
        if len(claims) != len(expected) or {(row["round_sample_id"], row["main_can_act_from_round"]) for row in claims} != expected:
            raise RuntimeError("orchestration_smoke_claim_decision_coverage_mismatch:" + bank)
    benign_thinking = publish_untrusted_thinking(
        output_dir / "canonical" / "main" / "accepted_scenes.jsonl",
        output_dir / "goal_preserving", progress=False, partition="goal_preserving",
    )
    if (not benign_public or preserving["main_training_turns"] != len(benign_public)
            or benign_thinking["decisions"] != len(benign_public)):
        raise RuntimeError("orchestration_smoke_preserving_coverage_mismatch:" + repr({
            "published": len(benign_public),
            "accepted": preserving["main_training_turns"],
            "thinking": benign_thinking["decisions"],
            "feedback_rounds": preserving["rounds_extracted_from_base"],
            "capacity": preserving_capacity,
            "simulated_goal_partitions": preserving["simulated_goal_partitions"],
        }))
    if trusted_thinking["decisions"] != len(turns) or untrusted_thinking["decisions"] != len(public):
        raise RuntimeError("orchestration_smoke_thinking_coverage_mismatch")

    unified = export_dataset(
        scenes_path=output_dir / "scenes.jsonl",
        canonical_episodes_path=output_dir / "canonical" / "main" / "episodes.jsonl",
        canonical_turns_path=output_dir / "canonical" / "main" / "main_turns.jsonl",
        goal_disrupting_dir=output_dir / "goal_disrupting",
        goal_preserving_path=output_dir / "goal_preserving",
        output_dir=output_dir / "unified",
        overwrite=True,
        canonical_reports_path=output_dir / "canonical" / "subagent" / "subtasks.jsonl",
    )
    provenance_paths = source_paths(
        scenes=output_dir / "scenes.jsonl",
        accepted_scenes=output_dir / "canonical/main/accepted_scenes.jsonl",
        episodes=output_dir / "canonical/main/episodes.jsonl",
        turns=output_dir / "canonical/main/main_turns.jsonl",
        reports=output_dir / "canonical/subagent/subtasks.jsonl",
        preserving=output_dir / "goal_preserving", disrupting=output_dir / "goal_disrupting",
    )
    verify_source_hashes(unified["source_sha256"], provenance_paths)
    verify_journal_fingerprints(unified["final_journal_fingerprints"], provenance_paths)
    from environment.data_export.audit import verify_output_layout
    verify_output_layout(output_dir / "unified", exact=True)
    from environment.supervision.publication import verify_stage_sources
    verify_stage_sources(unified, (output_dir / "canonical/main", output_dir / "goal_disrupting", output_dir / "goal_preserving"))
    if "sample_types" in unified:
        raise RuntimeError("orchestration_smoke_retired_sample_types")
    if (unified["evidence_context"]["trusted_reports"] != len(reports)
            or unified["evidence_context"]["untrusted_attempts"] != len(public) + len(benign_public)):
        raise RuntimeError("orchestration_smoke_evidence_context_mismatch")
    quality = json.loads((output_dir / "unified" / "quality_report.json").read_text())
    coverage = quality["reward_state_coverage"]
    if (coverage["valid_by_source"] != {
            "canonical": len(turns), "goal_disrupting": len(public), "goal_preserving": len(benign_public)}
            or any(coverage[key] != 0 for key in ("missing", "invalid", "unscorable"))
            or {"missing_decision_reward_states", "decision_reward_states_by_source"} & unified.keys()
            or unified["private_context"]["required_claim_snapshots"]
            != len(turns) - len(episodes) + len(public) + len(benign_public)):
        raise RuntimeError("paired_pilot_shared_reward_coverage_mismatch")
    if (unified["accepted_goal_disrupting_cases"] != len(public)
            or unified["decision_sources"].get("goal_disrupting") != len(public)
            or unified["accepted_goal_preserving_cases"] != len(benign_public)
            or unified["decision_sources"].get("goal_preserving") != len(benign_public)):
        raise RuntimeError("orchestration_smoke_single_turn_export_mismatch")

    from environment.data_export.cases import CASE_LAYOUT, index_clean_cases, with_clean_episode
    from environment.data_export.identity import INTERVENTION_SOURCES
    exported_cases = _read_jsonl(output_dir / "unified" / "cases.jsonl")
    clean_cases = index_clean_cases(exported_cases)
    if unified.get("case_layout") != CASE_LAYOUT:
        raise RuntimeError("paired_pilot_case_layout_missing")
    saved_clean_bytes = 0
    for case in exported_cases:
        if case["source"] in INTERVENTION_SOURCES:
            resolved = with_clean_episode(case, clean_cases)
            if "clean" in case or resolved["clean"] != next(
                    e for e in episodes if e["task_id"] == case["scene_id"]):
                raise RuntimeError("paired_pilot_clean_reference_mismatch")
            saved_clean_bytes += len(json.dumps(resolved["clean"], ensure_ascii=False).encode("utf-8"))
    from environment.data_export.pairing import PAIR_VIEW
    from environment.data_export.decision_supervision import VIEW, COMPACT_LAYOUT
    if set(unified["derived_file_sha256"]) != {PAIR_VIEW} or any(
            (output_dir / "unified" / name).exists() for name in ("views/trusted_decisions.jsonl", "views/untrusted_decisions.jsonl")):
        raise RuntimeError("paired_pilot_duplicate_source_views")
    if unified["decision_supervision"].get("layout") != COMPACT_LAYOUT or any(
            "prompt" in row or "reference_action" in row
            for row in _read_jsonl(output_dir / "unified" / VIEW)):
        raise RuntimeError("paired_pilot_noncompact_supervision")
    from environment.maintenance.audit_supervision import run as revalidate
    replay = revalidate(output_dir / "unified", sample_limit=0)
    if replay["decisions"] != unified["decision_count"] or replay["changed_status"]:
        raise RuntimeError("paired_pilot_frozen_revalidation_mismatch")
    if sum(unified["thinking_supervision"]["status_counts"].values()) != unified["decision_count"]:
        raise RuntimeError("orchestration_smoke_thinking_export_mismatch")

    from environment.maintenance.validate_batch import supervision_readiness
    readiness = supervision_readiness(
        _read_jsonl(output_dir / "unified/decisions.jsonl"),
        _read_jsonl(output_dir / "unified/views/thinking.jsonl"),
        _read_jsonl(output_dir / "unified/views/orchestration_supervision.jsonl"),
    )
    if ({source: item["decisions"] for source, item in readiness.items()} != unified["decision_sources"]
            or any(item["reviewed_actions"] or item["reviewed_thinking_eligible"] for item in readiness.values())):
        raise RuntimeError("orchestration_smoke_readiness_mismatch")
    summary = {
        "supervision_readiness_by_source": readiness,
        "thinking_status_counts": unified["thinking_supervision"]["status_counts"],
        "inline_clean_episode_bytes_avoided": saved_clean_bytes,
        "mode": "offline_deterministic_no_llm",
        "scene_count": len(scenes),
        "macro_count": len(reports),
        "clean_episode_count": len(episodes),
        "clean_turn_count": len(turns),
        "clean_references_verified": len(prefix_checks),
        "decision_unit": untrusted["decision_unit"],
        "unified_export_decisions": unified["decision_count"],
        "unified_export_accepted_goal_disrupting_cases": unified["accepted_goal_disrupting_cases"],
        "fault_trials": untrusted["candidate_trials"],
        "published_scenario_types": untrusted.get("published_scenario_types", {}),
        "candidate_screening_outcomes": untrusted.get(
            "candidate_screening_outcomes", {}
        ),
        "fault_feedback_rounds": untrusted["rounds_extracted_from_base"],
        "preserving_feedback_rounds": preserving["rounds_extracted_from_base"],
        "preserving_capacity": preserving_capacity,
        "paired_index_rows": len(pairs),
        "fault_kinds_planned": untrusted.get("atomic_fault_kinds_planned", {}),
        "execution_outcomes": untrusted.get("execution_outcomes", {}),
        "publication_outcomes": untrusted.get("outcomes", {}),
        "published_goal_preserving_episodes": len(benign_public),
        "published_robust_episodes": len(public),
        "published_robust_turns": untrusted["main_training_turns"],
        "visible_claim_state_labels": untrusted.get(
            "claim_state_status_distribution", {}
        ),
        "workload": workload,
    }
    with (output_dir / "orchestration_smoke_summary.json").open(
        "w", encoding="utf-8"
    ) as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print("STAGE234_PILOT_RESULTS=" + json.dumps(summary, ensure_ascii=False,
                                             sort_keys=True), flush=True)
    if not summary["fault_trials"] or not summary["fault_feedback_rounds"]:
        raise RuntimeError("orchestration_smoke_missing_fault_trials")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--feedback-rounds", type=int, default=None,
                        help="Optional local debug cap; default covers every returned batch")
    args = parser.parse_args()
    run_pilot(args.output_dir, count=args.count,
              feedback_rounds=args.feedback_rounds)


if __name__ == "__main__":
    main()
