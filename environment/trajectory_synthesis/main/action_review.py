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
        r"(?:next|another) (?:round|delegation) (?:should|must|to)|"
        r"(?:original|overall|final|user(?:'s)?) (?:question|goal|request|answer)"
        r".{0,140}(?:requires?|outputs?|fields?|calculate|metrics?)|"
        r"(?:omits?|missing|mismatch|output fields|return only)"
        r".{0,140}(?:original|overall|final|user(?:'s)?) (?:question|goal|request|answer))",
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




def context_limit_error(exc):
    """A deterministic server rejection is not a transient transport error."""
    while exc is not None:
        message = str(exc).casefold()
        if ("maximum context length" in message or "context_length_exceeded" in message
                or "context window exceeded" in message):
            return True
        exc = exc.__cause__
    return False


def _visible_report_already_rendered(report, prompt):
    """Require one actual done history entry with the exact two surfaces.

    A result quoted in the question, or a summary belonging to a different
    record, cannot stand in for a delivered report.
    """
    result, summary = report.get("result"), report.get("summary")
    if not isinstance(result, str) or not isinstance(summary, str):
        return False
    if not result or result == "-" or not summary:
        return False
    history = prompt.split("==== SUBTASK HISTORY ====\n", 1)
    if len(history) != 2:
        return False
    history = history[1].split("\n\n==== TEACHER-ONLY TASK PROGRESS GUIDANCE ====", 1)[0]
    entries = re.split(r"(?m)(?=^\[Attempt \d+\]|^  \[\d+\] [✅⚠️])", history)
    surfaces = re.compile(r"(?m)^ *├─ Result: " + re.escape('"' + result + '"')
                          + r"\n *[├└]─ Summary: " + re.escape(summary) + r"(?=\n|$)")
    return any("✅ done | Model:" in entry.split("\n", 1)[0]
               and surfaces.search(entry) for entry in entries)


def compact_public_round_contract(contract, prompt, assignments):
    """Request-only projection. The full internal reasoning guard stays intact.

    Exact report texts already rendered in O1 history need not be serialized
    again. Retain the entire row whenever either evidence surface is absent.
    Current tasks are separately supplied with their local semantic contract.
    """
    if contract is None:
        return None
    public = contract["public"]
    result = dict(public)
    reports = public.get("already_returned_reports")
    if isinstance(reports, list):
        # Do not drop a reported status merely because its text occurs elsewhere.
        # The canonical history contains explicit status on its own entry.
        visible = "==== SUBTASK HISTORY ====" in prompt
        if visible:
            remaining = [row for row in reports if not (
                row.get("status") == "done" and
                _visible_report_already_rendered(row, prompt))]
            result["already_returned_reports"] = remaining
            result["reports_already_in_history"] = len(reports) - len(remaining)
    current = public.get("current_round_tasks")
    if isinstance(current, list) and current == [{
        "instruction": item["target_instruction"],
        "context": item["context"],
        "source_ids": list(item["source_ids"]),
        "output_fields": list(item["output_fields"]),
        "needs_upstream": bool(item["needs_upstream"]),
    } for item in assignments]:
        result.pop("current_round_tasks")
    return result


def compact_completion_evidence(reports, prompt):
    if "==== SUBTASK HISTORY ====" not in prompt:
        return reports
    return [row for row in reports if not _visible_report_already_rendered(row, prompt)]


def compact_task_semantics(contract, instruction, source_ids, output_fields):
    """Keep every distinct condition, operator and witness; drop exact aliases."""
    out = dict(contract)
    for key, value in (("reference_instruction", instruction),
                       ("source_ids", source_ids), ("output_fields", output_fields)):
        if out.get(key) == value:
            out.pop(key, None)
    return out


def compact_trusted_review_payload(payload, assignments):
    """One current-round contract and one authored surface per task.

    The full original public history is retained. Exact code-appended
    evidence is represented in the corresponding contract slot, not twice.
    A differing or additional authored claim remains for independent review.
    """
    out = dict(payload)
    contracts = [dict(row) for row in out.get("current_round_task_contract", [])]
    tasks = [dict(row) for row in out.get("candidate_task_prose_only", [])]
    if len(contracts) != len(assignments) or len(tasks) != len(assignments):
        return out
    for contract, task, item in zip(contracts, tasks, assignments):
        if contract.get("semantic_contract"):
            contract["semantic_contract"] = compact_task_semantics(
                contract["semantic_contract"], item["target_instruction"],
                item["source_ids"], item["output_fields"])
        contract["public_source_descriptions"] = item.get("public_source_descriptions", [])
        context = item["context"]
        if context and task["context"].endswith(context):
            # The contract contains the exact suffix; the candidate contains
            # only the additional prose, not another copy of that suffix.
            task["context"] = task["context"][:-len(context)].rstrip()
    out["current_round_task_contract"] = contracts
    out["candidate_task_prose_only"] = tasks
    out.pop("task_prose_constraints", None)
    out.pop("expected_current_evidence_goals", None)
    if out.get("published_reasoning") == out.get("candidate_reasoning_only"):
        out.pop("published_reasoning", None)
    out["review_scope"] += (
        " Candidate context contains authored additions only; the exact "
        "code-owned upstream context is in its current_round_task_contract slot. "
        "An empty addition is legitimate. Compare local outputs against that "
        "slot, not against the final question. A correct intermediate handoff "
        "is not a missing final metric.")
    return out
