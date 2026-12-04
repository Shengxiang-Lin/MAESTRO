"""Evidence-centric dynamic requests for the Untrusted offline planner.

The frozen Macro DAG constrains *executability*; it is not the Main-Agent
delegation language. Each dispatch targets current evidence gaps and retains
only fields and identifiers that were already Main-visible at this round.
"""
from __future__ import annotations

from copy import deepcopy
import re

from environment.trajectory_synthesis.main.action.assignment import _assignment
from ..orchestration.reasoning_fidelity import derivation_instructions
from environment.decision_supervision import uses_task_aware_supervision
from environment.task_construction.execution.field_scope import repair_scope
from environment.task_construction.execution.alternative_access import (
    preferred_route, task_for_route, catalog_for_route, PRIMARY, MIRROR, INDEPENDENT,
)


_IDENT = re.compile(
    r"\b(?:KEY[12]-[A-Za-z0-9]+|MK-[A-Za-z0-9]+|RK-[A-Za-z0-9]+|"
    r"Case-\d+|Entry-\d+|Dossier-[A-Za-z0-9]+|PRJ-[A-Za-z0-9]+|"
    r"ENT-[A-Za-z0-9]+|EVT-[A-Za-z0-9]+|OBS-[A-Za-z0-9]+)\b", re.I,
)


def evidence_handoff_context(task, reports):
    """Preserve complete delivered parent groups; no truncated lookup keys."""
    if not task["depends_on"]:
        return "Use the original user question and the assigned source descriptions."
    groups = []
    for index, parent in enumerate(task["depends_on"], 1):
        finish = (reports[parent].get("finish_result") or {})
        groups.append(
            f"Earlier returned group {index}. Previously returned result: "
            + str(finish.get("result") or "")
            + "; Sub-Agent summary: " + str(finish.get("summary") or "")
        )
    return "\n\n".join(groups)


def _visible_identifiers(state, task: dict) -> list[str]:
    """Identifiers only from previously delivered natural-language reports."""
    found = []
    for parent in task["depends_on"]:
        report = state.public_reports.get(parent) or {}
        finish = report.get("finish_result") or {}
        # A complete typed delivery identifies which fields are actual
        # handoff obligations. Incidental identifiers in the Summary (or
        # citation strings) must not erase or replace the required key.
        from ..reporting.surface import delivered_records
        rows = delivered_records(finish.get("result"))
        fields = set(state.tasks[parent]["outputs"]["typed_relation"])
        if rows and all(set(row["values"]) == fields for row in rows):
            required = state.required_parent_fields(task, parent)
            identities = list(dict.fromkeys(
                value for row in rows
                for field, value in row["values"].items()
                if field in required and isinstance(value, str)
                and _IDENT.fullmatch(value)
            ))
        else:
            # Unparsed older prose: retain the conservative uniqueness
            # heuristic, never infer a key from private WorkProduct.
            text = " ".join(str(finish.get(k) or "") for k in ("result", "summary"))
            identities = list(dict.fromkeys(_IDENT.findall(text)))
        # A long candidate set does not identify the particular record
        # needed next. Do not require Main to reiterate all candidates.
        # Only uniquely established upstream identifiers constrain a new
        # evidence request; conflict-specific IDs are handled separately.
        if len(identities) == 1:
            found.extend(identities)
    return list(dict.fromkeys(found))[:4]


def _required_fields(state, task: dict) -> dict:
    return {
        parent: sorted(state.required_parent_fields(task, parent))
        for parent in task["depends_on"]
    }


def evidence_request(state, task_id: str, *, round_number: int,
                     retry: bool) -> dict:
    """Derive an executable evidence goal from the current *visible* state.

    No hidden Gold, fault label, future operation results, or unexecuted
    alternative sources are read. Source access is frozen by the task IR.
    """
    task = state.tasks[task_id]
    previous = state.current.get(task_id)
    issue = state.public_repair_issue(task_id) if previous else None
    target = list(task["outputs"]["typed_relation"])
    required = _required_fields(state, task)
    missing = []
    if previous is not None:
        missing = list(previous.runtime.get("missing_fields", []))
        if previous.runtime.get("report_fault_kind") == "report_missing":
            missing = target
        if previous.product is None:
            missing = target
        if previous.status == "stale":
            missing = target
    if (previous is not None and
            previous.runtime.get("report_fault_kind") == "report_missing"):
        operation = "retry_missing_evidence"
    elif issue and previous and previous.status not in {"missing", "partial", "stale"}:
        operation = "verify_conflicting_evidence"
    elif previous and previous.status == "missing":
        operation = "retry_missing_evidence"
    elif previous and previous.status == "partial":
        operation = "complete_partial_evidence"
    elif previous and previous.status == "stale":
        operation = "refresh_dependent_evidence"
    elif retry:
        operation = "recheck_prior_evidence"
    elif task["source_ids"]:
        operation = "retrieve_required_evidence"
    else:
        operation = "derive_from_returned_evidence"
    missing = list(dict.fromkeys(missing))
    focus = missing or target
    # Focus is a *public claim to inspect*, not a reduced output schema or
    # an executable operator slice. Keep the frozen Macro output contract.
    verification_focus = (
        state.public_verification_focus(task_id, issue=issue)
        if operation == "verify_conflicting_evidence" else None
    )
    identifiers = (
        list(dict.fromkeys(_IDENT.findall(issue)))[:4]
        if issue else _visible_identifiers(state, task)
    )
    if issue:
        justification = issue
    elif previous and previous.status == "missing":
        justification = "The earlier assignment returned no usable Finish Result."
    elif previous and previous.status == "partial":
        justification = (
            "The previous delivery lacks required evidence: "
            + ", ".join(missing or target) + "."
        )
    elif previous and previous.status == "stale":
        justification = (
            "Previously returned dependent evidence must be refreshed "
            "because an upstream result was superseded."
        )
    elif required:
        justification = (
            "The prerequisite Sub-Agent reports are available; the remaining "
            "goal requires " + ", ".join(focus) + "."
        )
    else:
        justification = (
            "The user question still requires the evidence fields "
            + ", ".join(focus) + "."
        )
    route = preferred_route(state, task_id) if retry else PRIMARY
    if route == MIRROR:
        justification += " The listed archive mirror provides the same requested records; use that endpoint instead of repeating the unsuccessful access."
    elif route == INDEPENDENT:
        justification += " The listed independent subject registry can supply the same required project-subject mapping after the missing delivery."
    routed_task = task_for_route(state.scene, task, route)
    primitives = [{
        "operation": node["op"],
        "source_id": node.get("source_id"),
        "acquisition": (node.get("evidence_acquisition") or {}).get("strategy"),
    } for node in routed_task["operator_chain"]]
    precise_scope = (
        repair_scope(state, task_id, focus, verification_focus)
        if uses_task_aware_supervision(state.scene) and retry else None
    )
    return {
        "request_id": f"R{round_number:02d}-E{task_id}",
        **({"acquisition_route": route} if route != PRIMARY else {}),
        **({"repair_scope": precise_scope} if precise_scope is not None else {}),
        "operation": operation,
        "target_fields": focus,
        "verification_focus": verification_focus,
        "required_parent_fields": required,
        "known_identifiers": identifiers,
        "unresolved_fields": missing,
        "authorized_source_ids": list(task["source_ids"]),
        "primitive_plan": primitives,
        "main_visible_justification": justification,
        "acceptance_criteria": [
            "Return only the requested evidence with its source provenance",
            "Preserve previously established identifiers and source scope",
            "Report missing or inconsistent fields explicitly",
        ],
        # Internal execution binding, NOT a public Main-Agent identifier.
        "execution_binding": {"macro_task_id": task_id},
    }


def evidence_assignment(state, task_id: str, *, catalog: dict,
                        model_alias: str, request: dict) -> dict:
    """Ground an O1 assignment in the current information gap.

    A source/tool contract may not be modified merely to make prose look
    better. One assignment can cover multiple field-level evidence needs.
    """
    canonical = state.tasks[task_id]
    route = request.get("acquisition_route", PRIMARY)
    task = task_for_route(state.scene, canonical, route)
    catalog = catalog_for_route(state.scene, canonical, catalog, route)
    modern = uses_task_aware_supervision(state.scene)
    base = _assignment(task, catalog, state.public_reports,
                       model_alias=model_alias, compile_contract=modern)
    fields = ", ".join(request["target_fields"])
    ids = ", ".join(request["known_identifiers"])
    operation = request["operation"]
    verification_focus = request.get("verification_focus")
    if operation == "verify_conflicting_evidence":
        objective = (
            "Reconcile the visible conflicting identifiers or values. "
            "Inspect the authorized observations, report which claims "
            "remain supported, and do not silently assume either is correct."
        )
    elif operation == "retry_missing_evidence":
        objective = (
            "The previous evidence acquisition returned no usable finding. "
            + ("Use the explicitly listed equivalent archive mirror to recover "
               "the missing evidence; this is not independent corroboration."
               if route == MIRROR else
               "Use the explicitly listed independent subject registry to acquire the missing mapping with its own provenance."
               if route == INDEPENDENT else
               "Repeat only the unresolved evidence retrieval and preserve "
               "any independent previously returned evidence.")
        )
    elif operation == "complete_partial_evidence":
        objective = (
            "The preceding handoff was partial. Obtain specifically the "
            "unavailable fields or remaining rows without redoing "
            "unrelated completed investigations."
        )
    elif operation == "refresh_dependent_evidence":
        objective = (
            "An upstream result has changed. Recompute only the evidence "
            "that depends on its current identifier or measurement; "
            "do not reuse the superseded dependent values."
        )
    elif operation == "derive_from_returned_evidence":
        objective = (
            "Use the already returned prerequisite observations to derive "
            "the still-required fields; do not acquire or invent "
            "an unrelated new source."
        )
    else:
        objective = (
            "Acquire the next missing evidence required by the question "
            "using the authorized source and prerequisite observations."
        )
    # In a multi-output Macro, a dispute can concern one input/claim even
    # though the legal task must still return every required output. State
    # which observable claim needs checking; do not assert either value true.
    if operation == "verify_conflicting_evidence" and verification_focus:
        attribute = verification_focus["attribute"]
        subject = verification_focus["subject"]
        witness = (
            "the Result and Summary of one returned report"
            if verification_focus["basis"] == "result_summary_disagreement"
            else "two explicit rows in the received Result"
            if verification_focus["basis"] == "intra_result_conflict"
            else "the requested task constraint and returned record"
            if verification_focus["basis"] == "scope_constraint_mismatch"
            else "the conflicting values and the explicitly assigned eligibility constraint"
            if verification_focus["basis"] == "contextual_filter_boundary_conflict"
            else "the earlier and newly returned lookup keys"
            if verification_focus["basis"] == "lookup_key_disagreement"
            else "the earlier operands and returned calculation"
            if verification_focus["basis"] == "joint_arithmetic_disagreement"
            else "the received candidate sets and the user's joint uniqueness constraint"
            if verification_focus["basis"] == "joint_candidate_uniqueness"
            else "the earlier candidate sets and returned intersection"
            if verification_focus["basis"] == "joint_set_disagreement"
            else "the already received, conflicting reports"
        )
        objective += (
            " Focus the verification on the reported " + attribute
            + " claim for " + subject + ", disputed in " + witness
            + ". Retain other required output fields in the final handoff,"
            " but do not describe those fields as independently verified"
            " merely because they were returned."
        )
    # For a single direct source candidate, make the requested check
    # explicit. Keep the full Macro output and tool requirements unchanged;
    # schema membership alone cannot establish that a source has the record.
    precise = request.get("repair_scope") or {}
    if operation == "verify_conflicting_evidence" and verification_focus:
        candidates = precise.get("field_scopes", [])
        if len(candidates) == 1 and candidates[0]["resolution"] == "single_source_candidate":
            candidate = candidates[0]["direct_acquisition_candidates"][0]
            objective += (" Prioritize checking this attribute in "
                          + candidate["source_id"]
                          + " using its assigned acquisition route.")
    context = (evidence_handoff_context(task, state.public_reports)
               if modern else base["context"])
    if ids:
        context += " Previously reported identifiers: " + ids + "."
    old_public = state.public_reports.get(task_id) or {}
    old_finish = old_public.get("finish_result") or {}
    observed_ids = list(dict.fromkeys(_IDENT.findall(
        str(old_finish.get("result") or "") + " "
        + str(old_finish.get("summary") or "")
    )))[:5]
    if verification_focus and operation == "verify_conflicting_evidence":
        context += (
            " Specific public claim to recheck: "
            + verification_focus["attribute"] + " for "
            + verification_focus["subject"] + "."
        )
    if observed_ids and operation in {
        "retry_missing_evidence", "complete_partial_evidence",
        "verify_conflicting_evidence", "recheck_prior_evidence",
    }:
        # Only name identifiers already sent back to Main, never hidden
        # missing rows inferred from Gold or the operator's future output.
        context += (
            " Identifiers visible in the earlier returned handoff: "
            + ", ".join(observed_ids) + "."
        )
    if operation == "complete_partial_evidence":
        if "remaining_rows" in request["target_fields"]:
            objective += (
                " Retrieve the complete applicable record set rather "
                "than copying the truncated prior subset. Preserve both "
                "previously seen and newly retrieved identifiers; "
                "report which rows remain unavailable. "
                "Do not infer the identity of any unseen row."
            )
        else:
            objective += (
                " Distinguish delivered field values from unavailable "
                "fields; do not replace missing fields with intermediate "
                "values that were not finally delivered."
            )
    elif operation == "retry_missing_evidence":
        objective += (
            " State the precise requested output fields and return a "
            "usable current handoff, without claiming the previous "
            "unsuccessful acquisition already established the answer."
        )
    elif operation == "verify_conflicting_evidence":
        objective += (
            " Preserve the competing previously reported identifiers "
            "and report any remaining disagreement rather than "
            "silently picking an unsupported candidate."
        )
    # Retain Trusted Main source/workflow specification and O1 tool routing;
    # narrow the actual evidence goal and constraints dynamically.
    focus = (
        "Recover the complete missing row set"
        if fields == "remaining_rows" else
        "Return precisely the requested evidence field(s): " + fields
    )
    if modern:
        # The focus is not a reduced return schema. The compiled contract
        # owns source/key/filter/join/compute obligations and full output.
        focus = ("Evidence need: recover the complete remaining rows"
                 if fields == "remaining_rows" else
                 "Evidence need: address " + fields)
        instruction = (
            objective + " " + focus + ". "
            + " ".join(derivation_instructions(task)) + " "
            + base["target_instruction"]
        )
    else:
        instruction = (
            objective + " " + focus + ". "
            + " ".join(derivation_instructions(task)) + " "
            + base["target_instruction"]
        )
    # v3 tool workflows may be long. Do not silently truncate the required
    # source/key/tool/output clauses at the tail of a repair instruction.
    if uses_task_aware_supervision(state.scene):
        base["target_instruction"] = instruction
        base["instruction_limit"] = 4500
    else:
        base["target_instruction"] = instruction[:1500]
    context += " Current evidence need: " + request["main_visible_justification"]
    base["context"] = context if modern else context[:3500]
    # Internal structured role marker: Main action output remains O1-only.
    # This makes the reasoning critic aware of the *requested* missing
    # evidence rather than the Macro's complete output schema.
    base["focus_fields"] = list(request["target_fields"])
    return base


def plan_evidence_batch(state, batch: list[str], *, round_number: int,
                        repairs: list[str], catalog: dict,
                        model_alias: str) -> tuple[list[dict], list[dict]]:
    # Plan at the field/evidence level first. A single executable operator
    # chain may satisfy several requests, which are grouped into one legal
    # dispatch. This avoids pretending that every field needs a separate
    # Agent call (or that a Macro ID is itself an evidence requirement).
    requests = []
    assignments = []
    for tid in batch:
        group = evidence_request(
            state, tid, round_number=round_number, retry=tid in repairs,
        )
        fields = list(dict.fromkeys(group["target_fields"]))
        group_ids = []
        for index, field in enumerate(fields):
            request = deepcopy(group)
            request["request_id"] = group["request_id"] + f"-F{index + 1:02d}"
            request["target_fields"] = [field]
            request["evidence_unit"] = {
                "field": field,
                "entity_identifiers": list(group["known_identifiers"]),
                "source_scope": list(group["authorized_source_ids"]),
                "needed_for": list(group["required_parent_fields"]),
            }
            requests.append(request)
            group_ids.append(request["request_id"])
        assignment = evidence_assignment(
            state, tid, catalog=catalog, model_alias=model_alias,
            request=group,
        )
        # This is private dispatch metadata: NEVER pass binding to Main LLM.
        assignment["grouped_request_ids"] = group_ids
        assignments.append(assignment)
    return requests, assignments


def schedule_evidence_requests(state, *, repairs: list[str],
                               ready: list[str], round_number: int,
                               max_parallel_tasks: int, catalog: dict,
                               model_alias: str) -> tuple[list[str], list[dict], list[dict]]:
    """Global evidence-gap-first scheduling over every eligible operation.

    The candidate set derives from the whole DAG and current WorkProducts.
    An evidence goal, not a Macro identifier, determines urgency; only then
    are requests mapped into parallel-safe executable Macro adapters.
    """
    candidates = list(dict.fromkeys(repairs + ready))
    if not candidates:
        return [], [], []
    goals = {
        tid: evidence_request(
            state, tid, round_number=round_number,
            retry=tid in repairs,
        ) for tid in candidates
    }
    priority = {
        "verify_conflicting_evidence": 0,
        "retry_missing_evidence": 1,
        "complete_partial_evidence": 2,
        "refresh_dependent_evidence": 3,
        "recheck_prior_evidence": 4,
        "retrieve_required_evidence": 5,
        "derive_from_returned_evidence": 6,
    }
    order = {tid: i for i, tid in enumerate(candidates)}
    # More affected descendants => more global information gain, but never
    # overturn an earlier correctness-critical verification/repair class.
    ranked = sorted(candidates, key=lambda tid: (
        priority.get(goals[tid]["operation"], 99),
        -len(state.decision_dependents(tid)),
        -len(goals[tid]["target_fields"]),
        order[tid],
    ))
    selected = []
    repair_set = set(repairs)
    for tid in ranked:
        if len(selected) >= max_parallel_tasks:
            break
        if not state.ready(tid):
            continue
        # Two tasks can share a round only when neither has a causal
        # dependency on the other's *new* evidence.
        if any(tid in state.decision_dependents(rep) for rep in repair_set
               if rep != tid):
            continue
        if any(
            tid in state.decision_dependents(other)
            or other in state.decision_dependents(tid)
            for other in selected
        ):
            continue
        selected.append(tid)
    requests, assignments = plan_evidence_batch(
        state, selected, round_number=round_number,
        repairs=repairs, catalog=catalog, model_alias=model_alias,
    )
    return selected, requests, assignments
