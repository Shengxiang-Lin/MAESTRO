"""Validation for the only maintained Stage-1 family: output-first task_plan.

Legacy approval, macro-first and typed-knowledge construction are retired.
The serialized spec version stays v4 for the current accepted Scene schema.
"""
from __future__ import annotations

VERSION = "maestro.problem_spec.v4"


def spec_issues(spec: dict) -> list[str]:
    errors = []
    if spec.get("version") != VERSION:
        errors.append("invalid_problem_version")
    if spec.get("reasoning_pattern") != "task_plan":
        errors.append("unsupported_stage1_reasoning_pattern")
    if spec.get("family") != "task_plan":
        errors.append("unsupported_stage1_family")
    # Retain the serialized field for historical replay, not generation.
    if spec.get("difficulty_target") not in {"medium", "hard", "ungraded"}:
        errors.append("unsupported_stage1_difficulty")
    if (spec.get("difficulty_target") == "ungraded") != (
        spec.get("macro_plan", {}).get("macro_task_range") is not None
    ):
        errors.append("stage1_macro_budget_policy_mismatch")
    if errors:
        return sorted(set(errors))
    from .task_plan import validate_spec
    return sorted(set(validate_spec(spec)))
