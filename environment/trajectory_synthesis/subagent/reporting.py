"""Turn frozen Oracle Macro evidence into realistic Sub-Agent finish reports.

The LLM may only verbalize results. Exact typed answers, source fact IDs,
operation traces, and completion status are immutable teacher-owned data.
"""
from __future__ import annotations

from copy import deepcopy
import json

from environment.task_construction.authoring.surface_quality import SCHEMA_LABELS
from .macro_claim_scope import compile_claim_contract, macro_claim_issues, normalize_report_language
from .oracle_review import entry_fact_index, positive_entry_provenance, mismatched_entry_refs
from .report_prompts import (
    CRITIC_SYSTEM, SUBAGENT_REPORT_AUTHOR_SYSTEM, SUBAGENT_REPORT_CRITIC_SYSTEM,
    CITED_REPORT_AUTHOR_SYSTEM, CITED_REPORT_CRITIC_SYSTEM,
)
from .report_contract import _canonical, _source_scoped_filter_steps, _teacher_contract
from .report_rendering import (
    _readable_value, _public_field_text, _readable_verified_answer,
    _PAST_ACTION, trace_narrative, _normalize_author_result, code_owned_result,
)
from .report_validation import (
    _TOOL_HALLUCINATION, _FACT_ID, _ASSERTED_FILTER_ACTION,
    _FILTER_NEGATION_OR_DEFERMENT, _scan_claims_completed_filter,
    _ALL_ACTIVE_ASSERTION, _macro_scope_issues, _o1_answer_requirements,
    _exact_single_field_scalar_text, _exact_structured_o1_answer,
    _o1_answer_issues, _guard,
)

PRESENTATION = "o1_cited_handoff_and_trace"


def requires_cited_result(record, *, is_terminal):
    """Specialist results must retain exact, replayable public records."""
    from environment.evidence_semantics.policy import specialist_tools
    return (not is_terminal or bool(specialist_tools(record))
            or record.get("closed_candidate_delivery") is True
            or bool(record.get("catalog_records")))


def author_critic_report(
    teacher_record: dict, *, question: str | None,
    author, critic, max_revisions: int = 2,
    is_terminal: bool = False,
) -> tuple[dict | None, dict]:
    """Review one current Task-Plan Sub-Agent handoff against immutable evidence.

    Cited handoffs use the exact code-owned Result. The Author supplies only
    Summary and Trace Summary for these handoffs. Concise terminal prose
    retains its existing independent answer review. A rejected report fails.
    """
    if type(max_revisions) is not int or not 0 <= max_revisions <= 8:
        raise ValueError("max_revisions must be 0..8")
    if teacher_record.get("result_encoding") != "typed_evidence_json_v1":
        raise ValueError("stage2_requires_current_typed_task_plan_evidence")
    contract = _teacher_contract(
        teacher_record, question=question, is_terminal=is_terminal,
    )
    contract["all_evidence_refs"] = sorted({
        ref for step in teacher_record["trace_summary"]["steps"]
        for ref in step["supporting_fact_refs"]
    } | set(teacher_record["trace_summary"]["answer_supporting_fact_refs"]))
    frozen_result = code_owned_result(teacher_record)
    contract["result_encoding"] = "typed_evidence_json_v1"
    contract["code_owned_expected_result"] = frozen_result
    contract["requires_o1_answer"] = True
    catalog_records = teacher_record.get("catalog_records", [])
    publish_cited = requires_cited_result(teacher_record, is_terminal=is_terminal)
    contract["frozen_public_result"] = publish_cited
    if not publish_cited:
        contract["answer_required_literals"] = _o1_answer_requirements(teacher_record)
    author_contract = deepcopy(contract)
    # Internal Oracle and graph metadata must never be echoed to Main.
    for field in ("overall_question_for_context_only",
                  "code_owned_expected_result", "macro_task_id", "note"):
        author_contract.pop(field, None)
    author_contract["stage_scope_note"] = (
        "Report only checks completed for THIS delegated task. "
        "Intermediate lookups and comparisons do not establish later "
        "eligibility or source agreement unless explicitly checked."
    )
    if publish_cited:
        author_contract["result_policy"] = "The application renders the exact cited Result; author only Summary and Trace Summary."
    failures = []
    for revision in range(max_revisions + 1):
        request = {
            "frozen_task_and_evidence": author_contract,
            "previous_review_feedback": [{
                "stage": f.get("stage"),
                "errors": f.get("errors", []),
                "reason": f.get("reason"),
                "repair_hint": (
                    "Revise the natural ANSWER, finish summary and execution "
                    "trace against only local evidence. Preserve all "
                    "entity/value associations and actual source-specific "
                    "filters. Do not imply downstream checks."
                    if f.get("stage") == "critic" else
                    "Replace internal generator words such as 'Macro' and "
                    "'Oracle' with natural descriptions of the current task "
                    "and its visible evidence. Public source IDs are allowed "
                    "when listed in source_context; never invent source IDs."
                    if f.get("stage") == "guard"
                    and any("technical_execution_jargon" in issue
                            or "internal_teacher_jargon" in issue
                            for issue in f.get("errors", [])) else
                    "Give ANSWER as a natural text string including every "
                    "required value and its field association. Structured "
                    "objects are accepted only on an exact Oracle match."
                    if f.get("stage") == "guard"
                    and "answer_invalid_length_or_type" in f.get("errors", [])
                    else
                    "The ANSWER omitted or mistyped one or more exact frozen "
                    "values listed in errors. Copy each missing literal "
                    "character-for-character from exact_oracle_answer, "
                    "keeping its original row/field association. Do not "
                    "derive PRJ- keys from Dossier IDs, alter route: keys, "
                    "or substitute values from contextual source examples. "
                    "Recheck ANSWER itself, not only SUMMARY or TRACE_SUMMARY."
                    if f.get("stage") == "guard"
                    and any(str(issue).startswith(
                        "answer_missing_required_values:"
                    ) for issue in f.get("errors", []))
                    else None
                ),
            } for f in failures[-2:]],
            "style": (
                "Act like a real Sub-Agent returning finish to Main-Agent. "
                "For typed code-owned outputs, return ANSWER, finish "
                "SUMMARY and trace_summary in the SAME response, not a "
                "programmatic table or machine JSON. Answer with all "
                "entities, dates, numbers and their correct associations. "
                "Give Main an O1-style recap of observed source evidence "
                "without inventing tool actions or later checks. The full "
                "Oracle relation remains frozen separately."
            ),
        }
        if publish_cited:
            request["style"] = (
                "Return BOTH summary and trace_summary as nonempty JSON strings in one object. "
                "Use escaped newlines inside trace_summary for chronological bullets. "
                "Explain the exact delivered records without copying the complete Result "
                "or inventing further observations."
            )
            request["previous_review_feedback"] = [{
                "stage": f.get("stage"), "errors": f.get("errors", []),
                "reason": f.get("reason"),
                "repair_hint": (
                    "Return both required keys, summary and trace_summary, as strings. "
                    "The trace_summary must be a nonempty chronological recap of 75-2800 "
                    "characters. Use escaped newlines for bullet points; do not omit the key "
                    "or return a nested object. Correct any other listed issues."
                    if "trace_summary_invalid_length_or_type" in f.get("errors", [])
                    else "Revise only summary and trace_summary against the frozen local evidence. "
                         "Do not assert agreement or disagreement not actually checked."
                ),
            } for f in failures[-2:]]
        try:
            candidate = author.complete_json(
                CITED_REPORT_AUTHOR_SYSTEM if publish_cited else SUBAGENT_REPORT_AUTHOR_SYSTEM,
                json.dumps(request, ensure_ascii=False),
            )
            raw_author_keys = sorted(candidate) if isinstance(candidate, dict) else []
            raw_trace = candidate.get("trace_summary") if isinstance(candidate, dict) else None
            raw_trace_type = type(raw_trace).__name__
            trace_present = isinstance(candidate, dict) and "trace_summary" in candidate
            # A list of nonempty text bullets is a lossless surface variant.
            # Missing, nested or mixed-type traces still fail the original Guard.
            trace_list_normalized = (isinstance(raw_trace, list) and bool(raw_trace)
                                     and all(isinstance(item, str) and item.strip()
                                             for item in raw_trace))
            if trace_list_normalized:
                candidate["trace_summary"] = "\n".join(raw_trace)
            ignored_model_result = isinstance(candidate, dict) and (
                "result" in candidate or (publish_cited and "answer" in candidate))
            structured_answer_coerced = False
            if isinstance(candidate, dict) and publish_cited:
                candidate = {
                    "result": frozen_result,
                    "summary": candidate.get("summary"),
                    "trace_summary": candidate.get("trace_summary"),
                    "status": "done",
                }
            elif isinstance(candidate, dict):
                authored_answer = candidate.get("answer")
                if type(authored_answer) in {int, float}:
                    exact = _exact_single_field_scalar_text(
                        authored_answer, contract,
                    )
                    if exact is not None:
                        authored_answer = exact
                if type(authored_answer) in {dict, list}:
                    normalized = _exact_structured_o1_answer(
                        authored_answer, contract,
                    )
                    if normalized is not None:
                        authored_answer = normalized
                        structured_answer_coerced = True
                candidate = {
                    "result": authored_answer,
                    "summary": candidate.get("summary"),
                    "trace_summary": candidate.get("trace_summary"),
                    "status": "done",
                }
            surface_rewrites = ([{"field": "trace_summary", "pattern": "text_list_to_string"}]
                                if trace_list_normalized else [])
            if isinstance(candidate, dict):
                fields = {
                    field for step in teacher_record["trace_summary"]["steps"]
                    for field in step["output_schema"]
                } | set(SCHEMA_LABELS) | {
                    step["operation"]
                    for step in teacher_record["trace_summary"]["steps"]
                }
                for field in (("summary", "trace_summary") if publish_cited
                              else ("result", "summary", "trace_summary")):
                    value = candidate.get(field)
                    if not isinstance(value, str):
                        continue
                    value = _public_field_text(value, fields)
                    revised, replacements = normalize_report_language(value)
                    candidate[field] = revised
                    surface_rewrites.extend(
                        {"field": field, "pattern": item} for item in replacements
                    )
            problems = _guard(candidate, contract)
            if problems:
                failures.append({
                    "stage": "guard", "errors": problems,
                    "preview": str(candidate)[:220],
                    "author_response_keys": raw_author_keys,
                    "trace_summary_present": trace_present,
                    "raw_trace_summary_type": raw_trace_type,
                    "raw_trace_summary_preview": repr(raw_trace)[:1000],
                    "candidate_result_type": type(
                        candidate.get("result")
                    ).__name__ if isinstance(candidate, dict) else None,
                    # Keep full short natural-language text only in the
                    # PRIVATE per-Macro review audit. The old preview lost
                    # summaries behind long structured result arrays.
                    "candidate_summary": (
                        candidate["summary"][:1000]
                        if isinstance(candidate, dict)
                        and isinstance(candidate.get("summary"), str)
                        else None
                    ),
                    "candidate_trace_summary": (
                        candidate.get("trace_summary",
                                      candidate.get("trace_narrative"))[:2800]
                        if isinstance(candidate, dict)
                        and isinstance(candidate.get(
                            "trace_summary", candidate.get("trace_narrative")
                        ), str) else None
                    ),
                })
                continue
            # The typed answer is independently checked by the Guard.
            # Never normalize or truncate the full frozen evidence JSON.
            normalized_result = candidate["result"]
            decision = critic.complete_json(
                CITED_REPORT_CRITIC_SYSTEM if publish_cited else SUBAGENT_REPORT_CRITIC_SYSTEM,
                json.dumps({
                    "frozen_task_and_evidence": contract,
                    "candidate_finish": {
                        "result": normalized_result,
                        "summary": candidate["summary"],
                        "trace_summary": candidate["trace_summary"],
                        "status": "done",
                    },
                    "author_result_was_structured": structured_answer_coerced,
                    "result_is_code_owned": publish_cited,
                }, ensure_ascii=False),
            )
            axes = (
                "grounded", "answer_scope_preserved",
                "evidence_scope_respected", "natural",
            )
            if (decision.get("verdict") == "pass"
                    and all(decision.get(axis) is True for axis in axes)):
                summary_text = candidate["summary"].strip()
                row = deepcopy(teacher_record)
                # This internal text remains a byte-exact structured Oracle
                # rendering for offline verification; it is NOT given to Main.
                row["answer_text"] = frozen_result
                row["trace_summary"]["narrative"] = candidate["trace_summary"].strip()
                # Code-owned, source-scoped observations are added AFTER
                # the LLM's natural-language prose has been independently
                # reviewed. They are taken from THIS Macro's delivered answer
                # rows, never from an unseen Source or downstream Gold.
                from .visible_evidence import (
                    witnessed_source_summary, compact_event_clause,
                )
                witnessed = (
                    witnessed_source_summary(teacher_record)
                    if teacher_record.get("evidence_trust_version") else ""
                )
                compact = teacher_record.get("compact_event_claim")
                if compact:
                    witnessed = (witnessed + " " + compact_event_clause(compact)).strip()
                from .auxiliary_evidence import render_context_claim
                context_claims = teacher_record.get("record_context_claims", [])
                if context_claims:
                    witnessed = " ".join(filter(None, [witnessed, *(
                        render_context_claim(claim) for claim in context_claims)]))
                # Publish the same Result reviewed by the Critic.
                row["finish_result"] = {
                    "result": normalized_result,
                    "status": "done",
                    "summary": (
                        summary_text + " " + witnessed
                        if witnessed else summary_text
                    ),
                }
                from .catalog_context import render_catalog
                if catalog_records:
                    row["finish_result"]["summary"] += "\n" + render_catalog(catalog_records)
                row["report_authoring"] = {
                    "status": "accepted",
                    "public_result_format": (
                        "typed_cited_result" if publish_cited
                        else "natural_answer"
                    ),
                    "oracle_result_immutable": True,
                    "result_is_code_owned": publish_cited,
                    **({"catalog_records_published": len(catalog_records)} if catalog_records else {}),
                    **({"context_claims_published": len(context_claims)} if context_claims else {}),
                    "ignored_model_result": ignored_model_result,
                    "verified_structured_answer_rendered": structured_answer_coerced,
                    "attempts": revision + 1,
                    "surface_rewrites": surface_rewrites,
                    "review": decision,
                    "exact_answer_immutable": True,
                    "presentation": PRESENTATION,
                    "grounding_note": (
                        "LLM narrative of deterministic oracle evidence, "
                        "NOT independently observed LLM Sub-Agent actions"
                    ),
                }
                return row, row["report_authoring"]
            failures.append({
                "stage": "critic", "reason": decision.get("reason"),
                "candidate_summary": candidate.get("summary"),
                "candidate_trace_summary": candidate.get("trace_summary"),
                "repair_hint": (
                    "Correct the summary and trace_summary against the exact delivered Result."
                    if publish_cited else
                    "Correct the natural answer and trace_summary, preserving "
                    "all original identifiers and their values, without "
                    "pre-filtering or changing frozen Oracle rows."
                ),
                "axes": {key: decision.get(key) for key in axes},
                "preview": str(candidate)[:220],
            })
        except Exception as exc:
            failures.append({
                "stage": "backend",
                "error_type": type(exc).__name__,
                "error": str(exc)[:220],
                **({"backend_diagnostic": {
                    "finish_reason": exc.diagnostic.get("finish_reason"),
                    "usage": exc.diagnostic.get("usage"),
                    "content": str(exc.diagnostic.get("content"))[:1000],
                }} if isinstance(getattr(exc, "diagnostic", None), dict) else {}),
            })
    return None, {
        "status": "failed",
        "attempts": max_revisions + 1,
        "failures": failures,
        "exact_answer_immutable": True,
    }

# Stage-local claims are checked against each Macro's own executed operations.
# A source scan cannot assert cross-report disagreement merely because the
# overall question mentions conflicting reports. A later compare_fields(ne)
# Macro may establish it after the two sources are joined.
