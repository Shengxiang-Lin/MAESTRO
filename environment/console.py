"""Compact, consistent console summaries for the three Environment phases.

Persisted JSON summaries remain authoritative. A capacity-only run never
claims to have published training decisions. No paths, schema IDs, counters
or validation policies are changed by this presentation layer.
"""
from __future__ import annotations

import json
from pathlib import Path

from tqdm.auto import tqdm

from environment.persistence import write_json_atomic

TASK = "Task Construction"
TRAJECTORY = "Trajectory Synthesis"
INTERVENTION = "Evidence Intervention"
SCENARIOS = ("I1", "I2", "I3", "II1", "II2", "II3")


def _line(label, values):
    parts = [f"{k}={v:,}" if type(v) is int else f"{k}={v}"
             for k, v in values.items() if v is not None]
    if parts:
        tqdm.write(f"  {label:<12} " + " | ".join(parts))


def announce(phase, *, config, output=None, mode=None):
    tqdm.write(f"\n[MAESTRO | {phase}]" + (f" ({mode})" if mode else ""))
    _line("Config", {"file": config})
    if output is not None:
        _line("Output", {"dir": output})


def summarize(phase, result, location):
    """Use optional keys only when present; avoid misleading default zeros."""
    status = str(result.get("status", "unknown")).upper()
    capacity_only = result.get("mode") == "capacity_only"
    tqdm.write(f"[MAESTRO | {phase}] {status}" +
               (" | CAPACITY ONLY — NOT PUBLISHED" if capacity_only else ""))
    if phase == TASK:
        _line("Tasks", {k: result.get(k) for k in ("requested","accepted","rejected")})
        quality = result.get("quality") or {}
        _line("Replay", {"pass":quality.get("replay_pass"),"fail":quality.get("replay_fail")})
    elif phase == TRAJECTORY:
        _line("Scenes", {"subagent":result.get("subagent_accepted_scenes"),
                         "canonical":result.get("main_accepted_scenes")})
        thinking = result.get("thinking") or {}
        _line("Reasoning", {"constructed":thinking.get("constructed"),
                            "requires_review":thinking.get("requires_review")})
    elif phase.startswith(INTERVENTION):
        cap = result.get("capacity") or {}
        _line("Inputs", {"scenes":result.get("input_scenes"),
                         "feedback_rounds":result.get("rounds_extracted_from_base"),
                         "trials":result.get("candidate_trials")})
        _line("Capacity", {"unique":cap.get("unique_visible_candidates"),
                           "capped":cap.get("capped_capacity"),"target":cap.get("target"),
                           "structural_gap":cap.get("structural_target_gap")})
        coverage = cap.get("eligible_by_scenario") or {}
        _line("Eligible", {s:coverage.get(s,0) for s in SCENARIOS} if coverage else {})
        if not capacity_only:
            _line("Publication", {"decisions":result.get("main_training_turns"),
                                  "review_attempts":cap.get("review_attempts"),
                                  "target_gap":cap.get("target_gap")})
            published = result.get("published_scenario_types") or {}
            if isinstance(published, dict):
                _line("Published", {s:published.get(s,0) for s in SCENARIOS} if published else {})
    _line("Summary", {"file":Path(location)})

def add_report_output(parser) -> None:
    """Uniform opt-in report path; default stdout remains machine-readable JSON."""
    parser.add_argument("--output", type=Path, help="Save full JSON and print compact summary")


def report_summary(kind: str, result: dict, location=None) -> None:
    """Print selected metrics only; never dump private hashes or report prose."""
    status = result.get("status")
    heading = f"[MAESTRO | {kind}]" + (f" {str(status).upper()}" if status else " DONE")
    tqdm.write(heading)
    if kind == "Unified Export":
        _line("Dataset", {"scenes": result.get("scene_count"), "cases": result.get("case_count"),
                          "decisions": result.get("decision_count"), "pairs": result.get("paired_decisions")})
        _line("Decisions", result.get("decision_sources") or {})
        _line("Thinking", (result.get("thinking_supervision") or {}).get("status_counts") or {})
    elif kind == "Batch Acceptance":
        _line("Tasks", {"candidates": result.get("question_candidates"),
                        "accepted": result.get("accepted_questions"),
                        "canonical": result.get("canonical_scenes")})
        _line("Publication", {"preserving": result.get("preserving_accepted"),
                              "preserving_target": result.get("preserving_target"),
                              "disrupting": result.get("disrupting_accepted"),
                              "disrupting_target": result.get("disrupting_target")})
        _line("Thinking", result.get("thinking_status_counts") or {})
        for name, counts in (result.get("scenario_counts_by_partition") or {}).items():
            _line("Scenarios", {"partition": name, **{s: counts.get(s, 0) for s in SCENARIOS}})
        for name, counts in (result.get("action_counts_by_partition") or {}).items():
            _line("Actions", {"partition": name, **counts})
        coverage = result.get("execution_coverage") or {}
        published = coverage.get("published") or {}
        _line("Coverage", {"dispatch_mismatches": coverage.get("canonical_dispatch_mismatch_count"),
                           "missing_tools": len(published["missing_registered_tools"])
                           if "missing_registered_tools" in published else None,
                           "unknown_tools": len(published["unknown_tools"])
                           if "unknown_tools" in published else None})
        _line("Checks", {"errors": len(result.get("errors", [])),
                         "warnings": len(result.get("quality_warnings", [])),
                         "requires_review": result.get("requires_manual_review")})
        for issue in result.get("errors", []):
            tqdm.write(f"  ERROR        {issue}")
        for issue in result.get("quality_warnings", []):
            tqdm.write(f"  WARNING      {issue}")
    elif kind == "Input Contract":
        _line("Rounds", {"environment": result.get("max_attempts"), "evaluation": result.get("evaluation_max_attempts")})
        _line("Tokens", {"context": result.get("context_tokens"), "completion": result.get("completion_tokens"),
                         "prompt_reserve": result.get("prompt_reserve_tokens"), "sft_max": result.get("training_max_length")})
        if result.get("round_budget_equal") is False:
            tqdm.write("  NOTE         Environment and evaluation round budgets differ.")
        _line("Policy", {"thinking": result.get("thinking_enabled"), "parser": result.get("reasoning_parser"),
                         "temperature": result.get("temperature"), "top_p": result.get("top_p"),
                         "pricing_visible": result.get("single_specialist_pricing_visible")})
        for split, info in (result.get("sft") or {}).items():
            _line(split, {"samples": info.get("count"),
                          "overlong": sum(info.get("excluded_by_training_length", {}).values()),
                          "prompt_reserve_exceeded": sum(info.get("exceeds_full_completion_reserve", {}).values())})
        if result.get("live"):
            _line("Live parity", {"exact": result["live"].get("exact_token_parity")})
    elif kind == "Lifecycle Audit":
        for section in ("published", "supervision_ready"):
            info = result.get(section) or {}
            _line(section, {"decisions": info.get("count"), **(info.get("tables") or {}).get("partition", {})})
            for issue in info.get("warnings", []):
                tqdm.write(f"  WARNING      {issue}")
        _line("Rejected", result.get("rejected") or {})
        for split, info in (result.get("selected_sft_splits") or {}).items():
            _line(split, {"decisions": info.get("count"), **(info.get("tables") or {}).get("partition", {})})
            for issue in info.get("warnings", []):
                tqdm.write(f"  WARNING      {split}: {issue}")
    elif kind == "Tool Coverage":
        unified = result.get("unified") or {}
        published = unified.get("published") or {}
        _line("Coverage", {"dispatch_mismatches": unified.get("canonical_dispatch_mismatch_count"),
                           "missing_tools": len(published["missing_registered_tools"])
                           if "missing_registered_tools" in published else None,
                           "unknown_tools": len(published["unknown_tools"])
                           if "unknown_tools" in published else None})
        _line("Assignments", published.get("assignments_by_tool") or {})
        for section in ("sft", "effective_sft"):
            for split, info in (result.get(section) or {}).items():
                _line(f"{section}/{split}", {"decisions": info.get("decisions"), **(info.get("assignments_by_tool") or {})})
    elif kind == "Evidence Opportunities":
        _line("Inputs", {"scenes": result.get("scenes")})
        _line("Opportunities", {k: v for k, v in (result.get("opportunities") or {}).items() if type(v) is int})
    elif kind == "Dataset Audit":
        _line("Dataset", {"scenes": result.get("scene_count"), "cases": result.get("case_count"),
                          "decisions": result.get("decision_count")})
        _line("Sources", result.get("source_counts") or {})
        _line("Actions", result.get("action_counts") or {})
        _line("Duplicates", {"exact_rows": result.get("exact_duplicate_decision_rows"),
                             "action_conflicts": result.get("action_contract_conflict_groups")})
        for issue in result.get("warnings", []):
            tqdm.write(f"  WARNING      {issue}")
    elif kind == "Supervision Quality":
        _line("Dataset", {"scenes": result.get("scene_count"), "decisions": result.get("decision_count")})
        for source, info in (result.get("reasoning_surface") or {}).items():
            _line(source, {"count": info.get("count"), "median_words": info.get("median_words"),
                           "max_words": info.get("max_words"), "unique": info.get("unique_normalized")})
    elif kind == "Supervision Audit":
        _line("Frozen bank", {"verified_files": result.get("verified_files"),
                              "decisions": result.get("decisions"), "eligible": result.get("eligible")})
        changed = result.get("changed_status")
        if changed is not None:
            _line("Comparison", {"changed_status": len(changed) if isinstance(changed, (list, dict)) else changed})
    elif kind == "Goal Contrast":
        _line("Catalogs", {"preserving": result.get("reference_rows"),
                           "disrupting": result.get("rows")})
        _line("Matches", {"pairs": result.get("pairs"), "same_field": result.get("same_field_pairs"),
                          "unmatched_disrupting": result.get("unmatched_rows"),
                          "unmatched_preserving": result.get("unmatched_reference_rows")})
        _line("Match levels", result.get("by_level") or {})
    elif kind == "Recovery Audit":
        _line("Episodes", {"published": result.get("published_episodes"),
                           "sampled": result.get("sampled_episodes"), "errors": result.get("error_count")})
        _line("Cases", result.get("case_statuses") or {})
        _line("Review", result.get("review_statuses") or {})
        for issue in result.get("errors", []):
            tqdm.write(f"  ERROR        {issue['round_sample_id']}: {issue['error']}")
    if location is not None:
        _line("Report", {"file": Path(location)})


def emit_report(kind: str, result: dict, output: Path | None = None) -> None:
    """Keep stdout JSON for existing automation, or persist it and show a summary."""
    if output is None:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    write_json_atomic(output, result, trailing_newline=True)
    report_summary(kind, result, output)
