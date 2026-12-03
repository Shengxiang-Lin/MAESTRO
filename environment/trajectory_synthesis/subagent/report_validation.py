"""Deterministic grounding and scope checks for authored Sub-Agent prose."""
from __future__ import annotations

import re

from environment.task_construction.authoring.surface_quality import SCHEMA_LABELS
from .macro_claim_scope import macro_claim_issues
from .oracle_review import entry_fact_index, positive_entry_provenance, mismatched_entry_refs
from .report_contract import _canonical
from .report_rendering import _readable_value, trace_narrative, _normalize_author_result


_TOOL_HALLUCINATION = re.compile(
    r"\b(?:GoogleSearchAction|VideoAnalysisAction|ParseAudioAction|"
    r"ImageAnalysisAction|ExtractUrlContentAction)\b"
    r"|\b(?:searched the (?:web|internet)|watched the video|"
    r"transcribed the audio|visited the website)\b",
    re.I,
)
_FACT_ID = re.compile(r"\b[A-Za-z][A-Za-z0-9_-]*:F[0-9A-Za-z_-]+\b")
_ASSERTED_FILTER_ACTION = re.compile(
    r"\b(?:filtered|excluded|removed|dropped|"
    r"screened\s+out|retained\s+only|"
    r"filtering\s+out|applied\s+(?:an?\s+)?filter)\b",
    re.I,
)
_FILTER_NEGATION_OR_DEFERMENT = re.compile(
    r"\b(?:without|not|never|no|none|neither|"
    r"did\s+not|was\s+not|were\s+not|has\s+not|have\s+not|"
    r"before|prior\s+to|pending|awaiting|rather\s+than|"
    r"left\s+for|reserved\s+for|deferred\s+to|"
    r"for\s+(?:later|future|subsequent|downstream))"
    r"(?:\s+[\w-]+){0,7}\s*$",
    re.I,
)


def _scan_claims_completed_filter(text: str) -> bool:
    """Only flag *asserted* filtering during a read-only source scan.

    References to a FUTURE filtering step or negated operations (e.g.
    "without filtering" and "no rows were excluded") are NOT claims
    that the current Macro filtered anything. Prior lexical matching
    incorrectly rejected such honest stage-boundary summaries.
    """
    for action in _ASSERTED_FILTER_ACTION.finditer(text):
        prefix = text[max(0, action.start() - 115):action.start()]
        prefix = re.split(r"[.;:!?\n]", prefix)[-1]
        if _FILTER_NEGATION_OR_DEFERMENT.search(prefix):
            continue
        # "Rows to be filtered in the next stage" describes intended
        # future work rather than work the current scan completed.
        if re.search(r"\b(?:to\s+be|will\s+be|would\s+be|"
                     r"can\s+be|may\s+be)\s*$", prefix, re.I):
            continue
        return True
    return False


# Detect only a POSITIVE assertion that the current relation contains
# exclusively active rows. "all rows contain the active field", "all
# records, including inactive ones" and "all active/inactive statuses"
# are NOT such assertions. Older broad \b all ... active \b matching
# falsely rejected 42 otherwise accurate Author attempts in one pilot.
_ALL_ACTIVE_ASSERTION = re.compile(
    r"\b(?:all|every|each)\s+(?:(?:of\s+)?the\s+)?"
    r"(?:(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|returned|retrieved|matched|selected|output|candidate|qualifying)\s+){0,3}"
    r"(?:records|rows|entries|items|candidates)\s+"
    r"(?:are|were|is|have\s+been|has\s+been)\s+"
    r"(?:marked\s+as\s+|flagged\s+as\s+|confirmed\s+as\s+)?active\b"
    r"|\b(?:only|exclusively)\s+active\s+"
    r"(?:rows|records|entries|items|candidates)\b"
    r"|\b(?:all|every|each)\s+(?:record|row|entry|item|candidate)\s+"
    r"(?:is|was|has\s+been)\s+(?:marked\s+as\s+)?active\b"
    r"|\b(?:all|every|each)\s+"
    r"(?:(?:returned|retrieved|matched|selected)\s+)?"
    r"(?:records|rows|entries|items|candidates)\s+"
    r"(?:have|had)\s+active\s+(?:=|status\s+(?:=|of|as))\s*"
    r"(?:true|yes)\b"
    r"|\bactive\s*(?:=|equals|is)\s*(?:true|yes)\s+"
    r"(?:for|across|in)\s+all\b"
    r"|\b(?:returned|retained|selected|identified|produced|"
    r"extracted|includes?|consists\s+of|contains?)\s+"
    r"(?:only|exclusively)\s+(?:records|rows|entries|items|candidates)\s+"
    r"(?:that\s+(?:are|were)\s+)?(?:marked\s+as\s+)?active\b"
    r"|\b(?:records|rows|entries|items|candidates)\s+"
    r"(?:are|were)\s+all\s+active\b",
    re.I,
)


def _macro_scope_issues(text: str, contract: dict) -> list[str]:
    """High-precision claims contradicted by the frozen Macro output/ops.

    A narrow evidence guard, not a complete semantic entailment checker.
    Only reject explicit strong claims with no present execution support.
    """
    rows = contract["exact_oracle_answer"]
    operations = set(contract["executed_operations_in_this_macro"])
    fields = set(contract["terminal_output_schema_of_this_macro"])
    terminal = contract["macro_is_terminal"]
    errors = []
    if "active" in fields and any(row.get("active") is False for row in rows):
        if _ALL_ACTIVE_ASSERTION.search(text):
            errors.append("claims_all_active_with_inactive_rows")
    if "approved" in fields and any(row.get("approved") is False for row in rows):
        if re.search(
            r"\b(?:all|every|each)\b.{0,85}\bapproved\b"
            r"|\bonly\s+approved\s+(?:entries|records|rows|categories)\b",
            text, re.I,
        ):
            errors.append("claims_all_approved_with_unapproved_rows")

    # A standalone source read cannot have filtered data. Upstream
    # workproducts are not involved in scan-only Macro Tasks.
    if operations == {"scan"} and not contract["upstream_handoffs"]:
        if _scan_claims_completed_filter(text):
            errors.append("scan_claims_unexecuted_filter")
        if "active" not in fields and re.search(
            r"\b(?:scanned|retrieved|extracted|identified|listed)\b"
            r".{0,80}\bactive\s+(?:entries|records|items)\b",
            text, re.I,
        ):
            errors.append("scan_claims_unobserved_active_status")
        if "approved" not in fields and re.search(
            r"\b(?:scanned|retrieved|extracted|identified)\b"
            r".{0,100}\bapproved\s+(?:translated\s+)?"
            r"(?:category\s+)?(?:labels|entries|records)\b",
            text, re.I,
        ):
            errors.append("scan_claims_unobserved_approval")
        if "cleared" not in fields and re.search(
            r"\b(?:satisfied|met|verified|passed)\b"
            r".{0,65}\bclearance\b",
            text, re.I,
        ):
            errors.append("scan_claims_unchecked_clearance")

    # An intermediate join that has no interval boundaries and no
    # compare step cannot establish that temporal conditions passed.
    if (not terminal and "compare_fields" not in operations
            and not any("step_start" in f or "step_end" in f
                        for f in fields)):
        if re.search(
            r"\b(?:verified|confirmed|checked|satisfied|passed)\b"
            r".{0,95}\b(?:event[\s_-]*step\s+(?:constraints|criteria)|"
            r"interval\s+(?:bounds|constraints)|"
            r"session\s+(?:window|interval)|time\s+(?:window|bounds))\b",
            text, re.I,
        ):
            errors.append("claims_unexecuted_temporal_verification")
    # Some joins only align the codebook and annotations. Their provenance
    # has no register observation to support an asserted status disagreement.
    sources = contract.get("available_provenance_sources")
    if sources is not None and "register" not in sources and re.search(
        r"\b(?:contains?|returned|found|identified|retained|selected)\b[^.!?]{0,100}"
        r"\b(?:observed|reported|binary)\s+status\s+"
        r"(?:differs?|disagrees?|conflicts?)\s+(?:from|with)\s+"
        r"(?:the\s+)?(?:master\s+)?(?:register|ledger)\b",
        text, re.I,
    ):
        errors.append("claims_comparison_without_register_evidence")
    return sorted(set(errors))


def _o1_answer_requirements(record: dict) -> list[str]:
    """Distinct delivered scalar values a natural answer must preserve."""
    values = []
    def collect(value):
        if value is None or isinstance(value, bool):
            return
        if isinstance(value, dict):
            for member in value.values():
                collect(member)
            return
        if isinstance(value, (tuple, list)):
            for member in value:
                collect(member)
            return
        if isinstance(value, (str, int, float)):
            literal = str(value).strip()
            if literal and literal not in values:
                values.append(literal)
    for row in record["answer"]:
        collect(row)
    return values


def _exact_single_field_scalar_text(value, contract: dict) -> str | None:
    """Canonical text only for a one-row, one-field, exact Oracle scalar.

    Intermediate Macro handoffs often return an opaque PRJ-/ENT-/EVT- key,
    and terminal answers may be short dates or numbers. A word count is not
    a meaningful evidence-quality test for either. This does NOT authorize
    shortened multi-field/multi-row results or altered identifiers.
    """
    rows = contract.get("exact_oracle_answer")
    if (not isinstance(rows, list) or len(rows) != 1
            or not isinstance(rows[0], dict) or len(rows[0]) != 1
            or type(value) not in {str, int, float}):
        return None
    original = next(iter(rows[0].values()))
    if type(original) not in {str, int, float}:
        return None
    exact = str(original).strip()
    return exact if exact and str(value).strip() == exact else None


def _exact_structured_o1_answer(value, contract: dict) -> str | None:
    """Render an EXACT typed Oracle match as the O1 finish(result) string.

    Current task-plan terminal goals often have a single outer 'answer'
    field whose value is a multi-field dict. Qwen may emit that inner dict
    instead of the requested prose. Never silently repair a merely
    similar/subset dict, wrong value/type or invented extra field.
    """
    rows = contract.get("exact_oracle_answer")
    if not isinstance(rows, list) or not all(
        isinstance(row, dict) for row in rows
    ):
        return None
    proposed = None
    if type(value) is dict:
        if (len(rows) == 1 and set(rows[0]) == {"answer"}
                and type(rows[0]["answer"]) is dict
                and _canonical(value) == _canonical(rows[0]["answer"])):
            proposed = [rows[0]]
        else:
            proposed = [value]
    elif type(value) is list and all(type(row) is dict for row in value):
        proposed = value
    else:
        return None
    if sorted(map(_canonical, proposed)) != sorted(map(_canonical, rows)):
        return None

    def format_row(row):
        if set(row) == {"answer"} and type(row["answer"]) is dict:
            row = row["answer"]
        return ", ".join(
            f"{SCHEMA_LABELS.get(field, field.replace('_', ' '))}: "
            f"{_readable_value(data)}"
            for field, data in row.items()
        )

    text = "; ".join(format_row(row) for row in proposed)
    if (not text or len(text) > 6500
            or _o1_answer_issues(text, contract)):
        return None
    return text


def _o1_answer_issues(answer: str, contract: dict) -> list[str]:
    if not isinstance(answer, str):
        return ["answer_invalid_length_or_type"]
    answer_text = answer.strip()
    # O1 finish(result) may be an exact key, short number, date, or concise
    # answer. Length is not evidence quality. The literal/association,
    # provenance and independent Critic checks below still apply.
    if not answer_text or len(answer_text) > 6500:
        return ["answer_invalid_length_or_type"]
    missing = []
    for literal in contract.get("answer_required_literals", []):
        # A trailing sentence period is punctuation, not part of an
        # identifier. For numbers only, reject decimal continuations.
        number = re.fullmatch(r"-?\d+(?:\.\d+)?", literal)
        left = r"(?<![A-Za-z0-9_.-])" if number else r"(?<![A-Za-z0-9_-])"
        right = (r"(?![A-Za-z0-9_-]|\.\d)" if number
                 else r"(?![A-Za-z0-9_-])")
        pattern = left + re.escape(literal) + right
        if not re.search(pattern, answer, re.I):
            missing.append(literal)
    return (
        ["answer_missing_required_values:" + ", ".join(missing[:8])]
        if missing else []
    )


def _guard(candidate: dict, contract: dict) -> list[str]:
    errors = []
    if not isinstance(candidate, dict):
        return ["report_not_object"]
    if candidate.get("status") != "done":
        errors.append("status_not_done_for_complete_oracle")
    if contract.get("frozen_public_result"):
        result_text = candidate.get("result")
        result_errors = ([] if result_text == contract.get("code_owned_expected_result")
                         else ["code_owned_typed_result_changed"])
    elif contract.get("requires_o1_answer"):
        result_text = candidate.get("result")
        result_errors = _o1_answer_issues(result_text, contract)
    elif contract.get("result_encoding") == "typed_evidence_json_v1":
        result_text = candidate.get("result")
        result_errors = (
            [] if result_text == contract.get("code_owned_expected_result")
            else ["code_owned_typed_result_changed"]
        )
    else:
        result_text, result_errors = _normalize_author_result(
            candidate.get("result"), contract["exact_oracle_answer"],
            contract["terminal_output_schema_of_this_macro"],
        )
    errors.extend(result_errors)
    summary = candidate.get("summary")
    if (not isinstance(summary, str)
            or not 25 <= len(summary.strip()) <= 750):
        errors.append("summary_invalid_length_or_type")
    narrative = (candidate.get("trace_summary")
                 if contract.get("requires_o1_answer")
                 else candidate.get("trace_narrative"))
    if contract.get("requires_o1_answer"):
        if (not isinstance(narrative, str)
                or not 75 <= len(narrative.strip()) <= 2800):
            errors.append("trace_summary_invalid_length_or_type")
    elif contract.get("requires_natural_trace"):
        if (not isinstance(narrative, str)
                or not 60 <= len(narrative.strip()) <= 1800):
            errors.append("trace_narrative_invalid_length_or_type")
    for field, value in (
        ("result", result_text), ("summary", summary),
        *((("trace_summary", narrative),) if
          contract.get("requires_o1_answer") else
          ((("trace_narrative", narrative),) if
           contract.get("requires_natural_trace") else ())),
    ):
        if not isinstance(value, str):
            continue
        if field == "result" and contract.get("frozen_public_result"):
            # The exact cited JSON was compared above. Prose-only rules
            # must not rewrite or misclassify its schema labels and refs.
            continue
        if re.search(r"\bwork_[a-z0-9_]+\b", value, re.I):
            errors.append(field + "_internal_macro_identifier")
        if (contract.get("requires_natural_trace")
                or contract.get("requires_o1_answer")):
            if re.search(
                r"\b(?:macro(?:s|\s+task)?|workproducts?|"
                # 'project' alone names a real source/domain entity, e.g.
                # 'Project event ledger' and 'project identifier'. Ban only
                # verb/adjective operator forms, not the domain noun.
                r"scan(?:ned)?|project(?:ed|ion)|join(?:ed)?|uniqued|"
                r"lookup_by_key|filter_eq|filter_gte|row\(s\)|"
                r"m\d+_op\d+)\b",
                value, re.I,
            ):
                errors.append(field + "_technical_execution_jargon")
        # Distinguish public source handles (e.g. M3_a, relation_2)
        # from invented or private identifiers (e.g. M3_op01). Only IDs
        # explicitly carried by this Macro's visible evidence sources pass.
        visible_source_ids = (
            set(contract.get("available_provenance_sources", []))
            & {
                source.get("source_id")
                for source in contract.get("source_context", [])
                if isinstance(source, dict)
            }
        )
        for source_token in re.findall(
            r"\b(?:M\d+_[a-z]\w*|relation_\d+)\b", value, re.I,
        ):
            if (re.fullmatch(r"M\d+_op\d+", source_token, re.I)
                    or source_token not in visible_source_ids):
                errors.append(field + "_technical_execution_jargon")
        if _TOOL_HALLUCINATION.search(value):
            errors.append(field + "_claims_unperformed_tool_or_media_action")
        if any(ref not in contract["all_evidence_refs"]
               for ref in _FACT_ID.findall(value)):
            errors.append(field + "_invented_fact_ref")
        if re.search(r"\b(?:gold program|teacher world|oracle|macro taskgraph|"
                     r"synthetic ground truth)\b", value, re.I):
            errors.append(field + "_internal_teacher_jargon")
        errors.extend(
            field + "_" + issue
            for issue in _macro_scope_issues(value, contract)
        )
        errors.extend(
            field + "_" + issue
            for issue in macro_claim_issues(
                value, contract.get("macro_claim_contract", {})
            )
        )
        if mismatched_entry_refs(
            value, contract.get("entry_fact_index", {}),
            contract.get("positive_entry_provenance"),
        ):
            errors.append(field + "_entry_fact_ref_mismatch")
        # Narrow, high-confidence check: claiming an archive was queried
        # *with the marker* is false when the verified lookup used a
        # downstream accession key. A marker mentioned as historical
        # context without this direct-query claim remains allowed.
        if any(
            step.get("lookup_keys")
            and step["lookup_keys"]["source_id"] == "archive"
            and step["lookup_keys"]["key_field"] != "marker_code"
            for step in contract["observed_operator_steps"]
        ):
            direct_marker = (
                r"\b(?:using|with|by)\s+(?:the\s+)?(?:upstream\s+)?"
                r"marker(?:\s+code)?\b[^.!?]{0,70}"
                r"\b(?:against|in|on)\s+(?:the\s+)?archive\b"
                r"|\barchive\s+(?:lookup|query)\b[^.!?]{0,65}"
                r"\b(?:using|with|by)\s+(?:the\s+)?(?:upstream\s+)?marker\b"
            )
            if re.search(direct_marker, value, re.I):
                errors.append(field + "_wrong_archive_lookup_key")
    return sorted(set(errors))




