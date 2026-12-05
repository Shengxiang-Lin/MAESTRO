"""Shared structural contract for serialized Main reference actions.

Only the native envelope is checked here. Task scope, evidence sufficiency,
tool authorization and answer correctness remain owned by their existing
review and replay validators.
"""
from __future__ import annotations

# Exact reviewed Main-action provenance shared by batch acceptance and training.
REVIEWED_MODES = frozenset({
    "llm_reviewed", "llm_reviewed_completion", "llm_reviewed_contract_frozen",
})


def reference_action_issue(action: object) -> str | None:
    """Return the first structural issue, or None for an accepted envelope."""
    if not isinstance(action, dict) or set(action) != {"action", "reasoning", "params"}:
        return "action_fields"
    if action["action"] not in {"delegate_task", "complete"}:
        return "action_type"
    if not isinstance(action["reasoning"], str) or not action["reasoning"].strip():
        return "reasoning"
    params = action["params"]
    if not isinstance(params, dict):
        return "action_params"
    if action["action"] == "delegate_task":
        tasks = params.get("tasks")
        if not isinstance(tasks, list) or not tasks:
            return "delegate_tasks"
    elif not isinstance(params.get("answer"), str):
        return "complete_answer"
    return None
