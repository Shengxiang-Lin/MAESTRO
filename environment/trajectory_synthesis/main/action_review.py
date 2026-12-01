"""Critic verdict checks and scoped re-review payloads."""
from __future__ import annotations

import re


def _critic_dispatch_rewrite_request(review: dict) -> bool:
    """Detect a likely out-of-scope suggestion, never auto-accept prose.

    A second INDEPENDENT review is required because a critique can still
    point to a genuine unsupported request in the authored instruction.
    """
    if not isinstance(review, dict) or review.get("verdict") != "fail":
        return False
    hint = (str(review.get("reason", "")) + " " +
            str(review.get("repair_hint", ""))).casefold()
    return bool(re.search(
        r"(?:split (?:the |this )?(?:task|investigation|lookup)|"
        r"separate (?:the |this )?(?:task|investigation) into|"
        r"(?:add|change|replace|modify|update|remove|drop|omit) .{0,100}"
        r"(?:output_fields|required_output_fields|output fields|fields to return|entity_final)|"
        r"(?:next|another) (?:round|delegation) (?:should|must|to))",
        hint,
    ))


def _critic_future_plan_objection(review: dict, reasoning: str) -> bool:
    """A located conditional-plan criticism deserves re-review, not auto-pass."""
    if not isinstance(review, dict) or review.get("verdict") != "fail":
        return False
    for issue in review.get("issues") or []:
        if not isinstance(issue, dict) or issue.get("field") != "reasoning":
            continue
        quote = issue.get("quote")
        if not isinstance(quote, str):
            continue
        prefix = re.split(r"\.\.\.|…", quote, maxsplit=1)[0].strip()
        if len(prefix) >= 12 and prefix in reasoning and re.search(
                r"\b(?:once|after|before|later|subsequently|so that|to enable)\b", prefix, re.I):
            return True
    return False


def _critic_completion_answer_objection(review: dict) -> bool:
    """A reviewer may be debating the frozen answer instead of prose."""
    if not isinstance(review, dict) or review.get("verdict") != "fail":
        return False
    reason = (str(review.get("reason", "")) + " " +
              str(review.get("repair_hint", ""))).casefold()
    return bool(re.search(
        r"(?:final answer|answer (?:is|was)|recalculate|"
        r"mathematically incorrect|calculation is (?:incorrect|wrong)|"
        r"replace (?:the )?(?:answer|result)|"
        r"requires? (?:dates|events) (?:in|after) 2025)",
        reason,
    ))


def _critic_review_passes(review: dict) -> bool:
    return (
        isinstance(review, dict)
        and review.get("verdict") == "pass"
        and all(review.get(key) is True for key in (
            "grounded", "assignment_fidelity", "o1_style",
        ))
    )


def _review_only_frozen_tool_objection(review: dict) -> bool:
    """An invalid tool critique is not a reason to reject reviewed prose.

    Re-review from a tool-neutral view; do not auto-accept the action.
    """
    if not isinstance(review, dict) or review.get("verdict") != "fail":
        return False
    reason = str(review.get("reason", "")) + " " + str(
        review.get("repair_hint", "")
    )
    return (
        bool(re.search(
            r"GoogleSearchAction|ExtractUrlContentAction|ExecuteCodeAction|"
            r"tool\s+(?:choice|selection|feasibility|availability)|"
            r"workspace://|simulated\s+source\s+tools", reason, re.I,
        ))
        and bool(re.search(
            r"(?:inappropriate|invalid|should\s+(?:not|instead)|"
            r"replace|cannot|violat|not\s+applicable|not\s+allowed|"
            r"wrong\s+tool)", reason, re.I,
        ))
    )


def _tool_neutral_review_payload(prompt: str, assignments: list[dict],
                                 candidate: dict) -> dict:
    # Remove tool-routing instructions only for the *second* reviewer
    # perspective. The published Action itself is not modified.
    question = prompt.split("==== QUESTION ====", 1)[-1].split(
        "====", 1
    )[0].strip()
    return {
        "current_user_question": question[:1800],
        "assignment_prose_goals_in_required_order": [{
            "expected_output_fields": a["output_fields"],
            "needs_upstream": a["needs_upstream"],
            "expected_context": a["context"],
        } for a in assignments],
        "candidate_prose_only": {
            "reasoning": candidate["reasoning"],
            "tasks": [{
                "task_instruction": re.sub(
                    r"(?:GoogleSearchAction|ExtractUrlContentAction|"
                    r"ExecuteCodeAction)", "[authorized tool]",
                    task["task_instruction"],
                ),
                "context": task["context"],
            } for task in candidate["params"]["tasks"]],
        },
        "fixed_tool_feasibility_already_checked": True,
        "review_rule": (
            "Review semantic task goal, accuracy, and visible history only. "
            "Tool choice and simulated source accessibility are outside scope."
        ),
    }


