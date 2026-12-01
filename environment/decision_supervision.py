"""Shared teacher-only progress contract for clean and faulted decisions.

Use the graph for task obligations, and only delivered public handoffs for
observations. Never treat a private executed node or a returned value as
verified truth. The contract is NOT part of the O1 policy prompt or action.
"""
from __future__ import annotations

import json

from environment.task_construction.execution.evidence_tools import (
    EXECUTION_TOOL_CONTRACT_VERSION, registered_o1_tool_names,
)

VERSION = "maestro.task_aware_decision.v1"


def uses_task_aware_supervision(scene: dict) -> bool:
    return scene.get("problem_spec", {}).get(
        "evidence_tool_contract_version") == EXECUTION_TOOL_CONTRACT_VERSION


def output_requirements(scene: dict) -> list[str]:
    """Semantic output names, not hidden answer values."""
    plan = scene.get("problem_spec", {}).get("macro_plan", {})
    spec = plan.get("goal_spec", {}).get("output_spec", {})
    bindings = spec.get("bindings", {})
    return list(dict.fromkeys(bindings.values())) or ["answer"]


def task_progress(scene: dict, delivered: dict, selected_ids: list[str],
                  *, requests=(), completing: bool = False) -> dict:
    """Build a pre-action teacher hint, never an extra policy input.

    Fields are graph-defined requested outputs, not claims that those fields
    were actually delivered. Raw report strings remain in the original history.
    No future source contents, Gold values, hidden repair outcomes, or graph IDs
    are copied into the author-facing projection.
    """
    graph = scene["macro_graph"]
    tasks = {task["task_id"]: task for task in graph["tasks"]}
    if (set(delivered) - set(tasks) or set(selected_ids) - set(tasks)
            or len(selected_ids) != len(set(selected_ids))):
        raise ValueError("decision_progress_unknown_or_duplicate_task")
    if completing and selected_ids:
        raise ValueError("decision_progress_completion_with_dispatch")
    requested = {}
    for req in requests:
        tid = req["execution_binding"]["macro_task_id"]
        if tid not in tasks or tid not in selected_ids:
            raise ValueError("decision_progress_request_outside_dispatch")
        requested.setdefault(tid, []).append(req)
    from environment.evidence_intervention.inspection.visible_claim_extraction import extract_visible_claims
    handoffs = []
    for tid, report in delivered.items():
        finish = report.get("finish_result") or {}
        value = finish.get("result")
        fields = list(tasks[tid]["outputs"]["typed_relation"])
        sources = tasks[tid]["source_ids"]
        claims, parse = extract_visible_claims(
            report, output_fields=fields,
            source_id=sources[0] if len(sources) == 1 else None,
        )
        # The parser abstains on unsupported prose. Its coverage is not
        # evidence of a missing field. Do not expose private provenance or
        # treat a reported value as verified truth.
        explicit = [{
            k: item[k] for k in ("subject", "attribute", "value", "surface")
        } for item in claims]
        recognized = {item["original_field"] for item in claims
                      if item.get("surface") == "result"}
        handoffs.append({
            "requested_fields": fields,
            "explicit_reported_claims": explicit[:24],
            "explicit_claim_count": len(explicit),
            "claim_excerpt_truncated": len(explicit) > 24,
            "claim_parse_mode": parse["parse_mode"],
            "recognized_result_fields": sorted(set(fields) & recognized),
            "unparsed_or_unobserved_requested_fields": sorted(set(fields) - recognized),
            "reported_status": finish.get("status"),
            "nonempty_result": isinstance(value, str) and bool(value.strip()),
        })
    declared = {
        "work_" + item["macro_id"]: item.get("output_schema", {})
        for item in scene.get("problem_spec", {}).get("macro_plan", {}).get("macro_tasks", [])
        if "macro_id" in item
    }
    pending = []
    for tid in selected_ids:
        task = tasks[tid]
        reqs = requested.get(tid, [])
        req = reqs[0] if reqs else {}
        # Grouped field requests must not overwrite each other. Distinguish
        # fields under investigation from the complete handoff schema.
        focus_fields = list(dict.fromkeys(
            field for item in reqs for field in item.get("target_fields", [])
        ))
        checks = []
        for item in reqs:
            for scope in (item.get("repair_scope") or {}).get("field_scopes", []):
                if scope not in checks:
                    checks.append(scope)
        pending.append({
            "current_focus_fields": focus_fields or list(task["outputs"]["typed_relation"]),
            "field_acquisition_candidates": checks,
            "required_outputs": list(task["outputs"]["typed_relation"]),
            "declared_output_types": {
                field: declared[tid][field]
                for field in task["outputs"]["typed_relation"]
                if field in declared.get(tid, {})
            },
            "prerequisite_fields": [
                list(tasks[parent]["outputs"]["typed_relation"])
                for parent in task["depends_on"] if parent in delivered
            ],
            "source_ids": list(task["source_ids"]),
            "operation": req.get("operation", "retrieve_required_evidence"
                                 if task["source_ids"] else
                                 "derive_from_returned_evidence"),
            "verification_focus": req.get("verification_focus"),
            "observed_need": req.get("main_visible_justification"),
            "observed_needs": list(dict.fromkeys(
                item["main_visible_justification"] for item in reqs
                if item.get("main_visible_justification")
            )),
        })
    return {
        "version": VERSION,
        "original_output_requirements": output_requirements(scene),
        "has_prior_feedback": bool(delivered),
        "received_handoffs": handoffs,
        "current_investigations": pending,
        # Only a structural progress signal. Counts are not evidence and must
        # not appear in the generated reasoning.
        "other_graph_steps_outstanding": len(set(tasks) - set(delivered)
                                              - set(selected_ids))
                                        if not completing else 0,
        "completion_authorized": completing,
    }


def author_context(prompt: str, progress: dict) -> str:
    """Additional AUTHOR/CRITIC context; never passed to the policy."""
    return prompt + (
        "\n\n==== TEACHER-ONLY TASK PROGRESS GUIDANCE ====\n"
        + json.dumps(progress, ensure_ascii=False)
        + "\nWrite a concise decision explanation tied to the original user goal. "
        "Distinguish requested fields from actual delivered findings. "
        "Parsed claims are reported assertions, not independently verified facts. "
        "A field unrecognized by the conservative parser is NOT necessarily missing; "
        "read the original report before asserting absence. "
        "A truncated claim excerpt is not the entire report. "
        "Identify what the existing reports support, what is still needed, "
        "and why the current action advances the original question. "
        "Use declared output types to distinguish identifiers from measurements. "
        "Explain the later purpose conditionally; do not turn it into a current "
        "task instruction or claim that a later result is already available. "
        "When a report has a visible issue, explain its concrete consequence "
        "for the user's constraint or required output and focus the action "
        "on that issue; preserve unrelated usable results. "
        "When there is no visible issue, do not invent missing evidence, "
        "conflict, or a prior failed attempt. A first-round action is planning. "
        "For completion, address every requested output and any required "
        "combination or calculation, not merely the last handoff. "
        "Do not cite this guidance, internal graph counts, hidden identifiers, "
        "or pending results. Treat the original question and public history "
        "as the sole evidence. Do not add fixed section headings."
    )


def action_surface_issues(action: dict) -> list[str]:
    """Exact native O1 envelope and tool names; no semantic inference."""
    if not isinstance(action, dict) or set(action) != {
        "action", "reasoning", "params",
    }:
        return ["invalid_action_envelope"]
    if not isinstance(action["reasoning"], str) or not action["reasoning"].strip():
        return ["empty_action_reasoning"]
    params = action["params"]
    if not isinstance(params, dict):
        return ["invalid_action_params"]
    if action["action"] == "complete":
        if (set(params) != {"answer"} or not isinstance(params["answer"], str)
                or not params["answer"].strip()):
            return ["invalid_completion_params"]
        return []
    if action["action"] != "delegate_task" or set(params) != {"tasks"}:
        return ["invalid_delegate_params"]
    if not isinstance(params["tasks"], list) or not params["tasks"]:
        return ["empty_delegate_batch"]
    issues = []
    registry = set(registered_o1_tool_names())
    for i, task in enumerate(params["tasks"]):
        if not isinstance(task, dict) or set(task) != {
            "task_instruction", "context", "model", "tools",
        }:
            issues.append(f"slot_{i}_invalid_task_keys")
            continue
        if (not isinstance(task["task_instruction"], str)
                or not task["task_instruction"].strip()
                or not isinstance(task["context"], str)
                or not isinstance(task["model"], str)
                or not task["model"].strip()):
            issues.append(f"slot_{i}_invalid_task_text")
        tools = task["tools"]
        if (not isinstance(tools, list)
                or any(not isinstance(x, str) or x not in registry for x in tools)
                or len(set(tools)) != len(tools)):
            issues.append(f"slot_{i}_invalid_tool_names")
    return issues
