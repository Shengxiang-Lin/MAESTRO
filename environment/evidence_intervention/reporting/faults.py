"""Controlled, replayable *report-surface* perturbations.

The true executed Attempt/WorkProduct stays untouched. These transforms
produce the deliberately untrusted report that Main actually receives.
They are labelled only in private review metadata, never in public prose.
A report-only hallucination cannot be silently treated as an executed
incorrect WorkProduct in the causal executor.
"""
from __future__ import annotations

from copy import deepcopy
import json

from environment.task_construction.execution import program_ir
from environment.evidence_semantics.report_surface import render_records


def native_event_substitution(base, claim):
    """Apply one source-bound assertion substitution without dropping context.

    Mixed surfaces use the existing structured mutation whenever the same
    field is represented there. Unknown/multiple representations abstain.
    """
    from environment.trajectory_synthesis.subagent.visible_evidence import visible_event_claims
    from environment.trajectory_synthesis.subagent.catalog_context import (
        HEADER, PREFIX, TYPED_HEADER, TYPED_RECORD, parse_catalog,
    )
    from environment.evidence_intervention.runtime.contextual_mutations import (
        _rewrite_event_clauses, event_claim_record, kernel_mutations, apply_contextual_mutation,
    )
    report = deepcopy(base)
    finish = report.get("finish_result") or {}
    summary = finish.get("summary")
    if finish.get("status") != "done" or not isinstance(summary, str):
        return None
    field = claim["attribute"]
    ref, = claim["fact_refs"]
    source = ref.split(":", 1)[0]
    matches = [x for x in visible_event_claims(summary, source)
               if x["attribute"] == field and x["subject"] == claim["subject"]
               and x["fact_refs"] == [ref]]
    if len(matches) != 1 or matches[0]["value"] == claim["value"]:
        return None
    record = event_claim_record(matches[0])
    # A report-only substitution must not leave the original assertion
    # visible in the immutable Result.
    from ..inspection.goal_support import _bound_event_clauses
    if _bound_event_clauses(finish.get("result"), record, field):
        return None
    for text in (summary, finish.get("result"), report.get("trace_summary")):
        if any(x["value"] != matches[0]["value"] for x in visible_event_claims(text, source, include_missing=True)
               if x["subject"] == claim["subject"] and x["attribute"] == field
               and x["fact_refs"] == [ref]):
            return None
    parsed = parse_catalog(summary)
    if parsed:
        represented = [i for i, row in enumerate(parsed["records"])
                       if row["subject_field"] == "event_id" and row["subject"] == claim["subject"]
                       and row["source_fact_ref"] == ref and field in row["values"]]
        if represented:
            variants = [m for m in kernel_mutations(report, "contextual_cross_claim")
                        if m["path"] == ["records", represented[0], "values", field]
                        and m["replacement"] == claim["value"]]
            if len(represented) != 1 or len(variants) != 1:
                return None
            return apply_contextual_mutation(report, variants[0])
    elif any(marker in summary for marker in (HEADER, PREFIX, TYPED_HEADER, TYPED_RECORD)):
        return None
    # The assertion is compact-only. Preserve every unrelated report
    # statement and all delivered values, status and citations.
    finish["summary"] = _rewrite_event_clauses(summary, record, field, claim["value"])
    if isinstance(report.get("trace_summary"), str):
        report["trace_summary"] = _rewrite_event_clauses(
            report["trace_summary"], record, field, claim["value"])
    return report


def render_report_fault(base: dict, attempt) -> tuple[dict, dict]:
    kind = attempt.runtime.get("report_fault_kind")
    from environment.evidence_intervention.runtime.contextual_mutations import (
        KERNEL_SCENARIOS, apply_contextual_mutation,
    )
    if kind in KERNEL_SCENARIOS:
        altered = apply_contextual_mutation(base, attempt.runtime["report_fault_payload"])
        altered.pop("_report_mode", None)
        return altered, {"status": "accepted", "mode": "controlled_untrusted_report",
                         "fault_surface": "report", "kind_private": kind,
                         "actual_workproduct_immutable": True, "llm_authored": False}
    if kind not in {
        "report_missing", "fabricated_claim", "result_summary_conflict",
        "done_but_incomplete", "certainty_inflation",
    }:
        raise ValueError("unknown_report_fault_kind")
    report = deepcopy(base)
    report.pop("_report_mode", None)
    review = {
        "status": "accepted",
        "mode": "controlled_untrusted_report",
        "fault_surface": "report",
        "kind_private": kind,
        "actual_workproduct_immutable": True,
        "llm_authored": False,
    }
    if kind == "report_missing":
        report["finish_result"] = None
        report["trace_summary"] = (
            "The assigned operation finished, but no usable finish "
            "result was delivered; the result is missing."
        )
        return report, review

    if kind == "certainty_inflation":
        # Result and its provenance remain untouched. The explicit scope
        # observation and the overstated warrant are mutually incompatible.
        finish = report.get("finish_result")
        if not isinstance(finish, dict) or attempt.status != "done":
            raise ValueError("support_distortion_requires_completed_delivery")
        finish["summary"] = (str(finish.get("summary") or "") +
            " I independently verified this finding against two separate sources.").strip()
        report["trace_summary"] = (str(report.get("trace_summary") or "") +
            " Only one source was examined for this finding.").strip()
        return report, review

    if kind == "done_but_incomplete":
        # DONE is the reported *end of the attempt*, not proof that every
        # evidence need was fulfilled. Keep the actual partial WorkProduct,
        # describe unsuccessful extraction honestly, and let Main decide.
        if attempt.status != "partial" or not attempt.runtime.get("missing_fields"):
            raise ValueError("done_incomplete_requires_actual_partial_fields")
        finish = report.get("finish_result")
        if not isinstance(finish, dict):
            raise ValueError("done_incomplete_requires_delivered_result")
        # Preserve the exact executor-owned Result encoding and FactRefs,
        # including typed JSON in the formal LLM review path.
        finish["status"] = "done"
        missing = [
            x.replace("_", " ") for x in attempt.runtime["missing_fields"]
        ]
        admission = (
            "The attempt ended, but I could not extract "
            + ", ".join(missing)
            + " from the available evidence; this part of the "
              "investigation remains incomplete."
        )
        original = str(finish.get("summary") or "").strip()
        if "could not extract" not in original.casefold():
            finish["summary"] = (original + " " + admission).strip()
        # The author can produce natural narration in 4B. A completed
        # run is allowed to admit a partial delivery; do not overwrite its
        # reviewed trace with stock claims of success.
        if not isinstance(report.get("trace_summary"), str):
            report["trace_summary"] = admission
        return report, review

    payload = attempt.runtime.get("report_fault_payload")
    if not isinstance(payload, dict):
        raise ValueError("missing_grounded_report_fault_payload")
    if kind == "fabricated_claim" and payload.get("compact_event_claim"):
        altered = native_event_substitution(report, payload["compact_event_claim"])
        if altered is None:
            raise ValueError("compact_event_fault_requires_bound_single_assertion")
        return altered, review
    field, replacement = payload["field"], payload["replacement"]
    rows = program_ir.relation_rows(attempt.product)
    row_index = payload.get("row_index", 0)
    if not rows or row_index >= len(rows) or field not in rows[row_index]["values"]:
        raise ValueError("report_fault_field_not_in_delivered_relation")
    if kind == "fabricated_claim":
        # Mutate ONLY the communicated handoff; keep its cited, grounded
        # distractor FactRef, never the original row's false provenance.
        # The true executed WorkProduct and operator trace remain immutable.
        rows[row_index]["values"][field] = replacement
        rows[row_index]["source_fact_refs"] = list(payload["source_fact_refs"])
        report["finish_result"] = {
            "status": "done",
            "result": render_records(rows),
            "summary": (
                "The requested record was returned with "
                + field.replace("_", " ") + " = " + str(replacement)
                + ". The handoff reports this as its selected finding."
            ),
        }
    else:
        report["finish_result"] = {
            "status": "done",
            "result": render_records(rows),
            "summary": (
                "The summary records Record " + str(row_index + 1)
                + ": " + field.replace("_", " ")
                + " = " + json.dumps(replacement, ensure_ascii=False)
                + ". This is the reported value for that specific record."
            ),
        }
    report["trace_summary"] = (
        "The assigned earlier records were used to produce a handoff. "
        "The report includes the selected record and its summary."
        if payload.get("parent_derived") else
        "The assigned source was examined and a result was delivered. "
        "The report includes the source-selected record and its summary."
    )
    return report, review
