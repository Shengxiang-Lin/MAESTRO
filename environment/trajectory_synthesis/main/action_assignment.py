"""Frozen task assignments and dependency-safe public context construction."""
from __future__ import annotations

import re
from environment.task_construction.execution.evidence_tools import (
    registered_o1_tool_names, tools_from_primitive_steps,
)
from .task_contract import compile_task_contract, public_identifier_join


def _short(value, limit=500) -> str:
    text = str(value).strip().replace("\n", " ")
    if len(text) <= limit:
        return text
    prefix = text[:max(0, limit - 3)]
    # Never manufacture an ID prefix by clipping through a token.
    pieces = prefix.rsplit(None, 1)
    return (pieces[0].rstrip() if len(pieces) == 2 else "") + "..."


def _prior_context(
    target: dict, delivered: dict[str, dict], *, max_chars: int = 3200,
) -> str:
    parents = target["depends_on"]
    if not parents:
        return ("Original user question and the named workspace source "
                "descriptions; this assignment requires no earlier result.")
    fragments = []
    for index, parent in enumerate(parents, 1):
        if parent not in delivered:
            raise ValueError("trusted_main_undelivered_parent_for_context")
        item = delivered[parent]
        result = item["finish_result"]
        from environment.trajectory_synthesis.subagent.catalog_context import TYPED_HEADER
        # The full typed catalog is in Main's public history. The handoff
        # preview must not append a clipped, unparsable duplicate header.
        narrative = result["summary"].split("\n" + TYPED_HEADER, 1)[0]
        fragments.append(
            (f"Earlier returned group {index}. " if
             "required_tools" in target and len(parents) > 1 else "")
            + "Previously returned result: " + _short(result["result"], 1400)
            + "; Sub-Agent summary: " + _short(narrative, 280)
        )
    return _short(" ".join(fragments), max_chars)


def _assignment(target: dict, catalog: dict[str, dict],
                delivered: dict[str, dict], *,
                model_alias: str = "model_1",
                compile_contract: bool = False) -> dict:
    source_ids = list(target["source_ids"])
    output = ", ".join(target["outputs"]["typed_relation"])
    sources = [
        f"{sid} ({catalog[sid]['title']}; "
        f"{catalog[sid]['modality_hint']}"
        + (f"; known URL: {catalog[sid]['resource_url']}"
           if catalog[sid].get("resource_url") else "")
        + ")"
        for sid in source_ids
    ]
    source_intro = (
        "Examine the assigned workspace source(s): " + "; ".join(sources)
        if sources else
        "Cross-reference the previously returned Sub-Agent findings"
    )
    has_keyed = any(
        step["op"] == "lookup_by_key"
        for step in target["operator_chain"]
    )
    if has_keyed:
        action = (
            "Use the record key provided by an earlier result to retrieve "
            "only the matching observation. Do not read an entire keyed table."
        )
    elif source_ids:
        action = (
            "Identify the candidates meeting the evidence described in "
            "the user question. Preserve their original identifiers."
        )
    else:
        action = (
            "Combine the returned records by their matching identifiers; "
            "do not invent missing evidence or apply future-stage filters."
        )
    workflows = []
    for step in target["operator_chain"]:
        contract = step.get("evidence_acquisition") or {}
        strategy = contract.get("strategy")
        if strategy == "search_then_extract":
            workflows.append(
                "First use GoogleSearchAction to locate a relevant page and "
                "obtain its URL; then use ExtractUrlContentAction with that "
                "returned URL and an evidence-specific browse_query. Do not "
                "assume the URL before searching."
            )
        elif strategy == "direct_extract":
            workflows.append(
                "Use ExtractUrlContentAction to inspect the supplied known "
                "source URL with a targeted browse_query."
            )
        elif strategy == "search_only":
            workflows.append(
                "Use GoogleSearchAction to retrieve supporting search "
                "snippets; a separate page extraction is not required."
            )
    if any(step.get("computation_execution") for step in target["operator_chain"]):
        workflows.append("Use ExecuteCodeAction to compute the required result from the available operands.")
    instruction = (
        f"{source_intro}. {action} "
        + " ".join(dict.fromkeys(workflows))
        + f" Return {output} and briefly explain "
          "which available observations support the finding."
    )
    if "required_tools" not in target:
        raise ValueError("trusted_main_frozen_acquisition_tools_missing")
    tools = list(target["required_tools"])
    if tools != tools_from_primitive_steps(target["operator_chain"]):
        raise ValueError("trusted_main_macro_acquisition_tool_drift")
    if any(name not in registered_o1_tool_names() for name in tools):
        raise ValueError("trusted_main_unknown_o1_tool_in_assignment")
    contract = compile_task_contract(target, catalog) if compile_contract else None
    if contract is not None:
        if not contract["operator_supported"]:
            raise ValueError("trusted_main_unsupported_local_task_operator")
        witness = public_identifier_join(target, delivered)
        if witness is not None:
            contract["observed_identifier_join"] = witness
        instruction = contract["reference_instruction"]
    endpoint = catalog[source_ids[0]].get("alternative_resource_url") if len(source_ids) == 1 else None
    return {
        **({"archive_mirror": {"endpoint": endpoint,
                               "selected": catalog[source_ids[0]].get("resource_url") == endpoint}}
           if endpoint else {}),
        **({"semantic_contract": contract} if contract is not None else {}),
        "target_instruction": instruction,
        "context": _prior_context(target, delivered),
        "model": model_alias,
        "tools": tools,
        "source_ids": source_ids,
        "public_source_descriptions": [{
            "source_id": sid,
            "title": catalog[sid]["title"],
            "modality": catalog[sid]["modality_hint"],
        } for sid in source_ids],
        "output_fields": list(target["outputs"]["typed_relation"]),
        "needs_upstream": bool(target["depends_on"]),
        "keyed_lookup": has_keyed,
    }


def proposed_template_action(assignments: list[dict]) -> dict:
    if not assignments:
        raise ValueError("trusted_main_no_assignments")
    if len(assignments) == 1:
        reason = (
            "The next investigation depends on the currently available "
            "evidence, so I will delegate this prerequisite before "
            "planning the following step."
        )
    else:
        reason = (
            "These investigations are independent at this point. I will "
            "delegate them together, then use the returned findings to "
            "plan the dependent follow-up work."
        )
    return {
        "action": "delegate_task",
        "reasoning": reason,
        "params": {"tasks": [{
            "task_instruction": item["target_instruction"],
            "context": item["context"],
            "model": item["model"],
            "tools": item["tools"],
        } for item in assignments]},
    }


