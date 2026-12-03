"""Validate reviewed Trusted Main histories against independent Question/Trusted Sub-Agent replay.

The deterministic rebuild is only a verifier, never a replacement for a
Trusted Main Clean Reference. Untrusted requires supplied Trusted Main episodes.
"""
from __future__ import annotations

from collections import defaultdict
import re

from environment.trajectory_synthesis.main.trajectory_builder import build_episode


def canonical_scope_conflict(assignment: dict, report: dict) -> bool:
    """Narrow public scope guard for an explicitly bound project ID.

    Do not compare arbitrary IDs in a report: only explicit positive
    claims that a dossier/event was mapped or linked to a project.
    """
    text = str(assignment.get("task_instruction") or "")
    assigned = set(re.findall(r"\bpreviously returned project[ _]id\s*['\"]?(PRJ-[A-Za-z0-9]+)", text, re.I))
    if len(assigned) != 1 or not re.search(r"project[ _]id\s*=\s*project[ _]id", text, re.I):
        return False
    finish = report.get("finish_result") or {}
    narrative = str(finish.get("summary") or "") + "\n" + str(report.get("trace_summary") or "")
    mapped = set(re.findall(
        r"\bmapped\s+(?:this|the) dossier\s+to\s+project\s+['\"]?(PRJ-[A-Za-z0-9]+)",
        narrative, re.I))
    linked = set(re.findall(r"\blinked\s+to\s+project\s+['\"]?(PRJ-[A-Za-z0-9]+)", narrative, re.I))
    return bool(len(mapped) == 1 and mapped == linked and mapped.isdisjoint(assigned))


def validate_clean_episode(expected: dict, supplied: dict) -> None:
    """Reject Trusted Main artifacts that changed trusted Trusted Sub-Agent observations.

    Main reasoning/instructions may differ; delegated batches and actually
    returned Finish Results must match the frozen, executable baseline.
    """
    if (supplied.get("task_id") != expected["task_id"]
            or supplied.get("clean_reference_id") !=
            expected["clean_reference_id"]
            or supplied.get("trusted_subagent_feedback") is not True):
        raise ValueError("untrusted_external_clean_reference_identity_mismatch")
    reference_steps = expected["trajectory"]
    candidate_steps = supplied.get("trajectory")
    if (not isinstance(candidate_steps, list)
            or len(candidate_steps) != len(reference_steps)):
        raise ValueError("untrusted_external_clean_schedule_mismatch")
    for reference, candidate in zip(reference_steps, candidate_steps):
        if (candidate.get("attempt") != reference["attempt"]
                or candidate.get("action") != reference["action"]):
            raise ValueError("untrusted_external_clean_action_mismatch")
        if reference["action"] == "complete":
            if candidate.get("params", {}).get("answer") != (
                reference["params"]["answer"]
            ):
                raise ValueError("untrusted_external_clean_answer_mismatch")
            continue
        actual = (candidate.get("result") or {}).get("subtask_results")
        trusted = reference["result"]["subtask_results"]
        assigned = (candidate.get("params") or {}).get("tasks")
        if (not isinstance(actual, list) or not isinstance(assigned, list)
                or len(actual) != len(trusted)
                or len(assigned) != len(trusted)):
            raise ValueError("untrusted_external_clean_batch_mismatch")
        for delivered, known, assignment in zip(actual, trusted, assigned):
            if canonical_scope_conflict(assignment, delivered):
                raise ValueError("untrusted_trusted_public_project_scope_conflict")
            if (delivered.get("finish_result") != known["finish_result"]
                    or delivered.get("model") != known["model"]):
                raise ValueError("untrusted_external_clean_report_mismatch")


def compile_canonical_prefixes(
    scenes: list[dict], reports: list[dict], *,
    max_rounds: int, sub_model: str, model_alias: str,
    clean_episodes: dict[str, dict],
) -> tuple[dict[str, dict], list[dict]]:
    grouped = defaultdict(list)
    for row in reports:
        grouped[row["scene_task_id"]].append(row)
    accepted, reviews = {}, []
    for scene in scenes:
        task_id = scene["task_id"]
        try:
            episode, _turns, _audit, status = build_episode(
                scene, grouped[task_id],
                author=None, critic=None, max_attempts=max_rounds,
                sub_model=sub_model, model_alias=model_alias,
                evidence_semantics_version=(clean_episodes.get(task_id) or {}).get("evidence_semantics_version"),
                public_goal_resolution=(clean_episodes.get(task_id) or {}).get("public_goal_resolution") is True,
            )
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            episode = None
            status = {"status": "rejected", "cause": str(exc)[:250]}
        if episode is not None and status.get("status") == "accepted":
            supplied = clean_episodes.get(task_id)
            try:
                if supplied is None:
                    raise ValueError("untrusted_external_clean_reference_missing")
                validate_clean_episode(episode, supplied)
            except (ValueError, TypeError, AttributeError) as exc:
                status = {"status": "rejected", "cause": str(exc)[:250]}
            else:
                accepted[task_id] = supplied
                episode = supplied
        reviews.append({
            "task_id": task_id,
            "status": "accepted" if task_id in accepted else "rejected",
            "cause": status.get("cause"),
            "trusted_decision_rounds": (
                len(episode["trajectory"]) if episode else 0
            ),
            "source": "validated_trusted_clean_reference",
            "mode": "reviewed_trusted_clean_reference",
        })
    return accepted, reviews
