"""Single canonical end-to-end orchestration and read-only quality reporting.

No second generator implementation: run the same tested source-scoped
builders and reviewers, changing only their destinations between stages.
"""
from __future__ import annotations

from collections import Counter

import copy
import json
from pathlib import Path

from environment.task_construction.construction import (
    construct_scenes, review_questions, read_jsonl,
    _construction_identity, _question_signature,
)
from environment.task_construction.auditing.report import quality_report, production_report



def _dump(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                    encoding="utf-8")
    temp.replace(path)


def audit_questions(args) -> dict:
    scenes = read_jsonl(args.scenes, limit=getattr(args, "max_records", None))
    result = quality_report(scenes, no_progress=getattr(args, "no_progress", False))
    if not getattr(args, "diagnostics", False):
        result = production_report(result)
    if getattr(args, "output", None) is not None:
        _dump(args.output, result)
        result["report_path"] = str(args.output)
    return result


def _generate_batch(args) -> dict:
    """One independently reproducible Scenario/Question generation round."""
    if bool(args.question_model) != bool(args.question_api_base):
        raise ValueError(
            "For optional Question Author/Critic, supply both "
            "--question-model and --question-api-base or neither"
        )
    if args.question_model and args.question_workers < 1:
        raise ValueError("--question-workers must be positive")
    root = args.output_dir
    report_path = root / "quality_report.json"
    summary_path = root / "summary.json"
    if not args.overwrite and summary_path.exists():
        raise FileExistsError(
            "Unified generation already completed; choose a new directory "
            "or enable overwrite"
        )
    staged = copy.copy(args)
    # Keep the meaningful item-level Scenario and compilation bars visible.
    staged.no_progress = getattr(args, "no_progress", False)
    staged.output_dir = root / "constructed"
    constructed_done = staged.output_dir / "summary.json"
    if constructed_done.is_file() and not args.overwrite:
        constructed_summary = json.loads(
            constructed_done.read_text(encoding="utf-8")
        )
        constructed_bank = staged.output_dir / "scenes.jsonl"
        if not constructed_bank.is_file():
            raise ValueError("constructed_summary_without_scene_bank")
        # Never silently reuse an unrelated frozen bank when a run was
        # interrupted AFTER construction but BEFORE final quality.
        previous_identity = constructed_summary.get("run_identity")
        current_identity = _construction_identity(staged)
        if previous_identity != current_identity:
            raise ValueError(
                "constructed bank belongs to different generation settings; "
                "choose another output directory or enable overwrite"
            )
    else:
        constructed_summary = construct_scenes(staged)
    scene_path = staged.output_dir / "scenes.jsonl"
    question_summary = None
    if args.question_model and constructed_summary["generated"] > 0:
        authored = copy.copy(args)
        authored.no_progress = getattr(args, "no_progress", False)
        # Fast preflight validation has its own bar only in verbose mode.
        authored.verbose_progress = getattr(args, "verbose_progress", False)
        authored.scenes = scene_path
        authored.output_dir = root / "questions"
        # Constructed bank is exactly the scene set; do not truncate.
        authored.max_records = None
        question_done = authored.output_dir / "summary.json"
        previous = (
            json.loads(question_done.read_text(encoding="utf-8"))
            if question_done.is_file() and not args.overwrite else {}
        )
        if (previous
                and previous.get("status") in {"done", "partial", "failed"}):
            if previous.get("source_scenes") != str(scene_path):
                raise ValueError("question_summary_source_mismatch")
            if not (authored.output_dir / "scenes.jsonl").exists():
                raise ValueError("question_summary_missing_scene_bank")
            prior_state = authored.output_dir / "question_authoring_progress.json"
            if not prior_state.is_file():
                raise ValueError(
                    "completed_question_bank_has_no_resume_checkpoint"
                )
            previous_signature = json.loads(
                prior_state.read_text(encoding="utf-8")
            ).get("signature")
            current_signature = _question_signature(
                authored, read_jsonl(scene_path)
            )
            if previous_signature != current_signature:
                raise ValueError(
                    "Question model, frozen input, or prompt code changed; "
                    "choose a new output directory or enable overwrite"
                )
            question_summary = previous
        else:
            question_summary = review_questions(authored)
        scene_path = authored.output_dir / "scenes.jsonl"
        # The quality report also performs strict independent replay from the
    # frozen Program/World (not simply accepting stored difficulty flags).
    audit_args = copy.copy(args)
    # Strict Replay still runs, but its extra per-item bar is opt-in.
    audit_args.no_progress = (getattr(args, "no_progress", False)
                              or not getattr(args, "verbose_progress", False))
    audit_args.scenes = scene_path
    audit_args.max_records = None
    audit_args.output = report_path
    report = audit_questions(audit_args)
    final_count = report["question_publishable"]
    failed_question_count = (
        question_summary.get("failed", 0) if question_summary else 0
    )
    summary = {
        # A completed fixed candidate batch is DONE even when legitimate
        # validation rejects some candidates. Acceptance is an outcome,
        # never a quota to be refilled or a reason to discard valid Scenes.
        "status": (
            "done" if final_count > 0 and report["status"] == "valid"
            else "failed" if final_count == 0 else "partial"
        ),
        "pipeline": "maestro_generate_question_v1",
        "source": constructed_summary["seed_source"],
        "requested": args.target,
        "candidate_count": args.target,
        "attempted": constructed_summary.get("attempted", args.target),
        "generated": final_count,
        "accepted": final_count,
        "rejected": args.target - final_count,
        "failed": args.target - final_count,
        "acceptance_rate": round(final_count / args.target, 4),
        "selection_policy": "fixed_initial_candidates_no_refill_no_quota_filter",
        "macro_task_range": list(args.macro_task_range),
        "joint_candidate_probability": args.joint_candidate_probability,
        "reference_media_probability": getattr(args, "reference_media_probability", 0.0),
        "initial_resource_scenes": sum(
            bool(row.get("public", {}).get("task_input", {}).get("resources"))
            for row in read_jsonl(scene_path)
        ),
        "initial_resource_count_histogram": dict(Counter(
            len(row.get("public", {}).get("task_input", {}).get("resources", []))
            for row in read_jsonl(scene_path)
        )),
        "initial_resource_modality_counts": dict(Counter(
            resource["type"] for row in read_jsonl(scene_path)
            for resource in row.get("public", {}).get("task_input", {}).get("resources", [])
        )),
        "failed_scenario": constructed_summary.get("failed", 0),
        "failed_question": failed_question_count,
        "failed_case_files": {
            "scenario": constructed_summary["failed_file"],
            "question": (
                str(root / "questions" / "failed.jsonl")
                if question_summary else None
            ),
        },
        "constructed_scenes": str(root / "constructed" / "scenes.jsonl"),
        "final_scenes": str(scene_path),
        "final_public_questions": str(scene_path.parent / "questions.jsonl"),
        "scenario_authoring": constructed_summary["scenario_authoring"],
        "question_authoring": (
            question_summary["question_results"] if question_summary
            else {"off": constructed_summary["generated"]}
        ),
        "macro_task_histogram": report.get("knowledge_world_grounding", {}).get("macro_count_histogram", {}),
        "realized_evidence_relations": report.get("realized_evidence_relations", {}),
        "quality": {
            "checked": report["checked"],
            "macro_graph_diversity": report["macro_graph_diversity"],
            "replay_pass": report["replay_pass"],
            "replay_fail": report["replay_fail"],
            "distinct_program_signatures": report["reasoning"][
                "unique_structural_program_signatures"],
            "distinct_question_shapes": report["question_surface"][
                "unique_abstract_shapes"],
        },
        "quality_report": str(report_path),
        "limitations": report["interpretation_limits"],
    }
    _dump(summary_path, summary)
    return summary


def construct_tasks(args) -> dict:
    """Review exactly one fixed candidate batch; retain every valid Scene.

    The Macro budget constrains feasible plans, not a difficulty quota.
    No candidates are added to refill post-construction review losses.
    """
    return _generate_batch(args)
