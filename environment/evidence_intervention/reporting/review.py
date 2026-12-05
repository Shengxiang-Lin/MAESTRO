"""Review the latest delivered Sub-Agent batch without executing new work.

The frozen canonical prefix and actual attempt versions define the evidence;
only the public report language may be revised.
"""
from __future__ import annotations

from copy import deepcopy

from environment.task_construction.execution.program_ir import Relation
from environment.trajectory_synthesis.main.trajectory_builder import _strict_reports
from ..decision_reward_replay import refresh_visible_claim_supervision
from ..state_machine import Attempt
from ..trajectory_builder import _as_public
from .author import naturalize_report
from environment.evidence_semantics.report_surface import sanitize_public_report


def _attempt_from_audit(task: dict, entry: dict) -> Attempt:
    runtime = entry["runtime"]
    # A previously executed attempt can become 'stale' or 'disputed' later.
    # Report the original delivery outcome rather than the *later* plan state.
    status = runtime.get("status", entry["status"])
    rows = entry["rows"]
    relation = None if status == "missing" else Relation(
        tuple(task["outputs"]["typed_relation"]), tuple({
            "values": deepcopy(row["values"]),
            "support": tuple(row["source_fact_refs"]),
        } for row in rows),
    )
    return Attempt(
        task_id=task["task_id"], version=entry["version"], status=status,
        product=relation,
        available_fields=tuple(runtime.get("available_fields", [])),
        used_parent_versions=entry["used_parent_versions"],
        runtime=deepcopy(runtime), cost=entry["cost"],
    )


def author_branch_reports(scene: dict, trusted_reports: list[dict],
                          episode: dict, audit: dict, *,
                          author=None, critic=None, max_revisions: int = 2,
                          on_report=None, resume_reports=None,
                          on_report_checkpoint=None) -> tuple[dict, dict]:
    """Review only actual, already simulated attempt returns.

    Reuse the canonical prefix reports verbatim. Do not schedule tasks,
    invoke Main or re-execute the underlying perturbed program.
    """
    episode, audit = deepcopy(episode), deepcopy(audit)
    # Untrusted changes the latest delivered report and may expose an
    # already-executed older record; it never adds a hidden verifier task.
    reviewed = _strict_reports(scene, trusted_reports)
    tasks = {t["task_id"]: t for t in scene["macro_graph"]["tasks"]}
    versions = audit["runtime"]["attempt_versions"]
    decision_ids = {
        d["round"]: d["task_ids"]
        for d in audit["decision_audit"] if d.get("decision_kind") == "delegate"
    }
    waves = scene["macro_graph"]["reference_waves"]
    fork = audit["branch_round"]
    review_rows = []
    saved_reports = list(resume_reports or [])
    if len(saved_reports) > len(audit["subagent_report_reviews"]):
        raise ValueError("untrusted_feedback_checkpoint_exceeds_report_count")
    for index, scheduled in enumerate(audit["subagent_report_reviews"]):
        tid, version, round_number = (
            scheduled["task_id"], scheduled["attempt_version"],
            scheduled["round"],
        )
        wave = (waves[round_number - 1] if round_number < fork
                else decision_ids[round_number])
        slot = wave.index(tid)
        step = next(
            x for x in episode["trajectory"]
            if x["action"] == "delegate_task" and x["attempt"] == round_number
        )
        old = step["result"]["subtask_results"][slot]
        record = next(
            v for v in versions[tid] if v["version"] == version
        )
        actual = _attempt_from_audit(tasks[tid], record)
        if index < len(saved_reports):
            cached = saved_reports[index]
            if (cached.get("ordinal") != index + 1
                    or cached.get("task_id") != tid
                    or cached.get("attempt_version") != version
                    or cached.get("round") != round_number
                    or cached.get("task_instruction") != old["task_instruction"]
                    or cached.get("model") != old["model"]):
                raise ValueError("untrusted_feedback_checkpoint_report_alignment_changed")
            report = deepcopy(cached["report"])
            status = deepcopy(cached["authoring"])
        else:
            report, status = naturalize_report(
                tasks[tid], actual,
                instruction=old["task_instruction"], model_alias=old["model"],
                reviewed=reviewed.get(tid), author=author, critic=critic,
                max_revisions=max_revisions,
            )
            if on_report_checkpoint is not None:
                on_report_checkpoint({
                    "ordinal": index + 1,
                    "task_id": tid,
                    "attempt_version": version,
                    "round": round_number,
                    "task_instruction": old["task_instruction"],
                    "model": old["model"],
                    "report": deepcopy(report),
                    "authoring": deepcopy(status),
                })
        report["subtask_index"] = slot
        step["result"]["subtask_results"][slot] = _as_public(
            sanitize_public_report(report)
        )
        review_rows.append({
            **scheduled, "authoring": deepcopy(status),
        })
        if round_number == fork - 1:
            for fault in audit["faults"]:
                if fault["task_id"] == tid:
                    fault["report_mode"] = deepcopy(status)
        if on_report is not None:
            on_report(status)
    audit["subagent_report_reviews"] = review_rows
    refresh_visible_claim_supervision(scene, episode, audit)
    return episode, audit
