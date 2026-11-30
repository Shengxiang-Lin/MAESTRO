"""Frozen evidence and task-scoped contracts for Sub-Agent reports."""
from __future__ import annotations

import json

from .macro_claim_scope import compile_claim_contract
from .oracle_review import entry_fact_index, positive_entry_provenance


def _canonical(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"))


def _source_scoped_filter_steps(steps: list[dict]) -> list[dict]:
    """Attribute a local filter to the most recent direct evidence source.

    Source identifiers live on source-reading operations. Subsequent
    filter/project operations usually have source_id=None, so a Critic
    looking only at the LAST filter can misattribute earlier filters.
    Join/aggregation breaks the single-source scope; never guess a source
    for those downstream operations.
    """
    active_source = None
    scoped = []
    for i, step in enumerate(steps, 1):
        operation = step["operation"]
        if step.get("source_id") is not None:
            active_source = step["source_id"]
        elif operation in {
            "join", "unique", "count_aggregate", "compare_select",
            "derive_comparison", "derive_percentage", "goal_compute",
            "goal_format",
        }:
            active_source = None
        if active_source is not None and operation.startswith("filter_"):
            scoped.append({
                "step_number": i,
                "source_id": active_source,
                "condition": step["action"],
            })
    return scoped


def _teacher_contract(record: dict, *, question: str | None,
                      is_terminal: bool) -> dict:
    trace = record["trace_summary"]
    rows = record["answer"]
    if not isinstance(rows, list) or not isinstance(trace, dict):
        raise ValueError("invalid_teacher_answer_or_trace")
    if rows != [entry["values"] for entry in record["answer_with_provenance"]]:
        raise ValueError("oracle_answer_provenance_mismatch")
    steps = trace["steps"]
    if not isinstance(steps, list) or not steps:
        raise ValueError("oracle_has_no_evidence_steps")
    allowed = set(trace["available_evidence_source_ids"])
    all_refs = {
        ref for step in steps for ref in step["supporting_fact_refs"]
    } | set(trace["answer_supporting_fact_refs"])
    if any(ref.split(":", 1)[0] not in allowed for ref in all_refs):
        raise ValueError("oracle_unauthorized_source_ref")
    for step in steps:
        if any(atom["fact_ref"] not in step["supporting_fact_refs"]
               for atom in step["evidence_atoms"]):
            raise ValueError("oracle_atom_reference_inconsistent")
    return {
        "macro_claim_contract": compile_claim_contract(record),
        "overall_question_for_context_only": question,
        "macro_task_id": record["macro_task_id"],
        "macro_is_terminal": is_terminal,
        "upstream_handoffs": record["depends_on"],
        "authorized_direct_sources": record["authorized_source_ids"],
        "available_provenance_sources": sorted(allowed),
        # Grounded names and source roles come from Stage 1, not SQL op IDs.
        "source_context": trace.get("source_context", []),
        "result_overview": {
            "row_count": len(rows),
            "sample_rows": rows[:3],
            "additional_rows_not_shown": max(0, len(rows) - 3),
        },
        "terminal_output_schema_of_this_macro": record["output_schema"],
        "exact_oracle_answer": rows,
        "entry_fact_index": entry_fact_index(record),
        "positive_entry_provenance": positive_entry_provenance(record),
        "executed_operations_in_this_macro": [
            step["operation"] for step in steps
        ],
        # Review-only disambiguation: each checked condition is tied to
        # the source that was actually read, not the last filter in a list.
        "source_scoped_filter_steps": _source_scoped_filter_steps(steps),
        "stage_scope_note": (
            "Only these operators were executed in this Macro. "
            "An intermediate join/scan does not imply later eligibility "
            "filters; preserve the complete input rows and report only "
            "what THIS Macro established."
        ),
        "answer_supporting_fact_refs": trace["answer_supporting_fact_refs"],
        "observed_operator_steps": [
            {
                "action": step["action"],
                "operation": step["operation"],
                "source_id": step.get("source_id"),
                "source_title": next((
                    src["title"] for src in trace.get("source_context", [])
                    if src["source_id"] == step.get("source_id")
                ), None),
                "observed_result": step["observed_result"],
                "output_row_count": step["output_row_count"],
                "source_fact_refs": step["supporting_fact_refs"][:16],
                "sampled_evidence_atoms": step["evidence_atoms"][:4],
                "lookup_keys": step.get("lookup_keys"),
                "remaining_atoms_omitted": max(
                    0, step["evidence_atoms_total"] - 4
                ),
            }
            for step in steps
        ],
        "note": (
            "Ground truth is the exact oracle relation. Evidence is from "
            "fictional structured sources, not actual media/tool inspection. "
            "A Macro may produce an intermediate relation rather than the "
            "final overall question answer."
        ),
    }


