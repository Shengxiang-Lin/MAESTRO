"""Extract explicit typed claims from the Sub-Agent text Main actually received.

This parser does not inspect the World, Oracle, private execution product, or
future Sub-Agent output. It intentionally abstains on free-form narratives.
The caller may attach source provenance from the known delegated task, but
must not mistake provenance for correctness or independent verification.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from hashlib import sha256

from environment.evidence_intervention.inspection.claim_comparison import _SCOPE_KEYS, _RECORD_KEYS

from environment.trajectory_synthesis.subagent.visible_evidence import (
    visible_year_claims, visible_event_claims,
)
from environment.task_construction.authoring.surface_quality import SCHEMA_LABELS

SUBJECT_FIELDS = (
    "case_id", "candidate_id", "entry_label", "accession_id",
    "record_key_1", "record_key_2", "marker_code",
    # A route identifies the *same candidate mapping* across independent
    # reference reports. It is not the project-wide subject: one project
    # legitimately contains several different route candidates.
    "route_key", "project_id", "event_id", "entity_final", "entity_0",
    "entity_1", "entity_2", "entity_3",
)
_SCALAR = (str, int, float, bool)
_SUMMARY_PAIR = re.compile(
    r"\b(?P<subject>(?:(?:Case|Entry)-\d{2,5}|Dossier-[A-Za-z0-9]+))\s*"
    r"(?::|,)\s*(?P<field>[A-Za-z][A-Za-z0-9_]*)\s*"
    r"=\s*(?P<value>-?\d+(?:\.\d+)?|true|false)\b"
    r"(?=$|[\s,.;!?])", re.I,
)
_CASE_LIST = re.compile(
    r"^The current task returned (?P<count>\d+) case identifiers?:\s*"
    r"(?P<ids>(?:(?:Case-\d+|Dossier-[A-Za-z0-9]+)"
    r"(?:,\s*(?:Case-\d+|Dossier-[A-Za-z0-9]+))*))\.$", re.I,
)
_NATURAL_RECORDS = re.compile(
    r"^(?:The current task returned (?P<count>\d+) record\(s\)|"
    r"The handoff contains (?P<delivered>\d+) delivered records): "
    r"(?P<body>.+)\.$", re.I,
)
_NATURAL_SINGLE = re.compile(
    r"^The delivered record contains (?P<body>.+)\.$", re.I,
)


def _parse_current_record_prose(result: str, fields: set[str]) -> list[dict] | None:
    """Conservatively recover full rows from code-owned natural Result text.

    This compatibility path is for already-generated Stage-2/4 reports.
    It never reconstructs fields from the private World or Gold.
    """
    found = _NATURAL_RECORDS.fullmatch(result.strip())
    single = _NATURAL_SINGLE.fullmatch(result.strip()) if not found else None
    if not found and not single:
        return None
    body = (found or single).group("body")
    expected = (int(found.group("count") or found.group("delivered"))
                if found else 1)
    labels = {}
    for field in fields:
        labels[field.lower().replace("_", " ")] = field
        labels[SCHEMA_LABELS.get(field, field.replace("_", " ")).lower()] = field
    rows = []
    for record in body.split("; "):
        values = {}
        for part in record.split(", "):
            if ": " not in part:
                return None
            label, value = part.split(": ", 1)
            field = labels.get(label.lower())
            if not field or field in values or not value.strip():
                return None
            raw = value.strip()
            if re.fullmatch(r"-?\d+(?:\.\d+)?", raw):
                parsed = _parse_scalar(raw)
            elif raw.lower() in ("yes", "no"):
                parsed = raw.lower() == "yes"
            elif raw.lower() in ("not specified", "not delivered", "unavailable"):
                parsed = None
            else:
                parsed = raw
            values[field] = parsed
        if not values:
            return None
        rows.append(values)
    return rows if len(rows) == expected else None


_DELIVERED_CASE_ID = re.compile(
    r"(?:Case-\d+|Dossier-[A-Za-z0-9]+)", re.I,
)
_CASE_HUMAN_LIST = re.compile(
    r"(?:Case-\d+|Dossier-[A-Za-z0-9]+)"
    r"(?:\s*(?:,|;|\band\b)\s*"
    r"(?:Case-\d+|Dossier-[A-Za-z0-9]+))*",
    re.I,
)


_COUNT_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
_LIST_COUNT = re.compile(
    r"\b(?P<count>\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
    r"\s+(?:case identifiers?|cases?|dossiers?|identifiers?)\b", re.I,
)
# Match only explicit quoted strings, dates and identifier-valued assignments.
# Without a subject AND an output-contract field, do not create a claim.
_STRING_PAIR = re.compile(
    r'\b(?P<subject>(?:Case-\d{2,5}|Entry-\d{2,5}|'
    r'Dossier-[A-Za-z0-9]+|PRJ-[A-Za-z0-9]+))'
    r'\s*(?::|,)\s*(?P<field>[A-Za-z][A-Za-z0-9_]*)'
    r'\s*=\s*(?P<value>"(?:[^"\\]|\\.)*"|'
    r'\d{4}-\d{2}-\d{2}|'
    r'(?:Case|Entry|Dossier|PRJ|ENT|MK|RK)-[A-Za-z0-9-]+)'
    r'(?=$|[\s,.;!?])', re.I,
)


def _literal_case_mentions(result: str) -> list[str]:
    """Read a complete, affirmative identifier list from public Result.

    Oxford lists are supported; negative or qualified mentions abstain.
    No value is inferred from private World, assignment or Gold.
    """
    opening = result.strip().split(". ", 1)[0].rstrip(".")
    lead, colon, values = opening.partition(":")
    if not colon or not re.search(
        r"\b(?:match(?:es|ed)?|return(?:s|ed)?|found|identified|"
        r"contain(?:s|ed)?|include(?:s|d)?|records?)\b",
        lead, re.I,
    ):
        return []
    if re.search(r"\b(?:no|not|excluded|rejected|except)\b", lead, re.I):
        return []
    # Normalize only list punctuation. Every token must still be a literal
    # identifier; mentions embedded in explanations do not qualify.
    normalized = re.sub(r",\s+and\s+", ", ", values.strip(), flags=re.I)
    normalized = re.sub(r"\s+and\s+", ", ", normalized, flags=re.I)
    normalized = re.sub(r";\s*", ", ", normalized)
    ids = [part.strip() for part in normalized.split(",")]
    if not ids or any(
        not _DELIVERED_CASE_ID.fullmatch(part) for part in ids
    ):
        return []
    if len(ids) != len({value.casefold() for value in ids}):
        return []
    expected = _LIST_COUNT.search(lead)
    if expected:
        token = expected.group("count").casefold()
        count = int(token) if token.isdigit() else _COUNT_WORDS[token]
        if count != len(ids):
            return []
    return ids


def _typed_scalar(value):
    return type(value) in _SCALAR and (
        not isinstance(value, str) or bool(value.strip())
    )


def _parse_scalar(text: str):
    lower = text.lower()
    if lower in ("true", "false"):
        return lower == "true"
    if "." in text:
        return float(text)
    return int(text)


def _row_subject(row):
    return next((k for k in SUBJECT_FIELDS
                 if isinstance(row.get(k), str) and row[k].strip()), None)


def _record_scopes(rows, result, source_id):
    """Public observation qualifiers or conservative report-local row identity.

    Same entity is not sufficient for comparing multiple measurements. A
    repeated subject without a common record key/citation is local only.
    Explicit Record N Summary claims reuse the corresponding Result scope.
    """
    subjects = Counter()
    for item in rows:
        row = item.get("values", item)
        key = _row_subject(row)
        subjects[(key, row.get(key)) if key else (None, source_id)] += 1
    scopes = []
    for i, item in enumerate(rows):
        row = item.get("values", item)
        key = _row_subject(row)
        group = (key, row.get(key)) if key else (None, source_id)
        qualifiers = {k: row[k] for k in sorted(_SCOPE_KEYS)
                      if k in row and _typed_scalar(row[k])}
        strong = {k: row[k] for k in _RECORD_KEYS if k in row and _typed_scalar(row[k])}
        if "observation_id" in qualifiers:
            # A changed measurement year for the SAME observation must
            # remain comparable. Explicit version qualifiers are separate.
            identity = {k: qualifiers[k] for k in
                        ("observation_id", "record_version", "version") if k in qualifiers}
            scope = "observation:" + json.dumps(identity, sort_keys=True, ensure_ascii=False)
        elif qualifiers:
            scope = "observation:" + json.dumps({**strong, **qualifiers}, sort_keys=True, ensure_ascii=False)
        elif strong:
            scope = "record_key:" + json.dumps(strong, sort_keys=True, ensure_ascii=False)
        elif subjects[group] > 1:
            refs = item.get("source_fact_refs", [])
            if isinstance(refs, list) and refs and all(isinstance(x, str) for x in refs):
                scope = "cited_record:" + json.dumps(sorted(set(refs)), ensure_ascii=False)
            else:
                # This token is private matching metadata, not a public fact.
                fingerprint = sha256(result.encode("utf-8")).hexdigest()[:16]
                scope = f"local_record:{fingerprint}:{i+1}"
        else:
            scope = "same_record"
        scopes.append(scope)
    return scopes


def extract_visible_claims(report: dict, *, output_fields: list[str],
                           source_id: str | None) -> tuple[list[dict], dict]:
    """Return literal claims and parser diagnostics for one public delivery.

    JSON result rows are included only if the main-visible Result contains
    the typed value and identifier. A source-specific, explicit year digest
    may contribute additional Summary claims, including contradictions
    to Result claims. No private relation rows are substituted.
    """
    finish = report.get("finish_result")
    if not isinstance(finish, dict) or finish.get("status") not in {
        "done", "partial",
    }:
        return [], {"status": (finish or {}).get("status", "missing"),
                    "parsed": False, "parse_mode": "not_completed"}
    result, summary = finish.get("result"), finish.get("summary")
    claims = []
    declared = set(output_fields)
    modes = set()

    def add(subject, field, value, surface, refs=None, *, scope="same_record", record_index=None):
        if (not isinstance(subject, str) or not subject.strip()
                or not isinstance(field, str) or not field
                or not _typed_scalar(value)):
            return
        # Different schema fields are NOT automatically the same fact:
        # reported_year_a and reported_year_b may refer to distinct events.
        # An inter-report conflict requires an explicit shared property.
        claims.append({
            "subject": subject, "attribute": field,
            "original_field": field, "valid_scope": scope,
            **({"record_index": record_index} if record_index is not None else {}),
            "value": value, "surface": surface,
            "source_id": source_id,
            "fact_refs": list(refs or []),
            "declared_output_field": field in declared,
        })

    scoped_rows, scopes = [], []
    if isinstance(result, str):
        from environment.evidence_intervention.reporting.surface import delivered_records
        parsed = delivered_records(result)
        if isinstance(parsed, list):
            modes.add("structured_result")
            scoped_rows = parsed
            scopes = _record_scopes(parsed, result, source_id)
            for index, item in enumerate(parsed):
                if not isinstance(item, dict):
                    continue
                row = item.get("values", item)
                if not isinstance(row, dict):
                    continue
                subject_field = next((
                    k for k in SUBJECT_FIELDS
                    if isinstance(row.get(k), str) and row[k].strip()
                ), None)
                if subject_field is None:
                    # Single-source scalar statistics often return only
                    # e.g. {metric_a: 7}, without an entity key. Retain
                    # them as SOURCE-SCOPED observations, not as a shared
                    # entity that could produce false corroboration.
                    scalar_fields = [
                        field for field, value in row.items()
                        if field in declared and _typed_scalar(value)
                    ]
                    if (source_id is None or len(declared) != 1
                            or len(scalar_fields) != 1):
                        continue
                    subject = "source:" + source_id
                else:
                    subject = row[subject_field]
                refs = item.get("source_fact_refs", [])
                if not isinstance(refs, list) or not all(
                    isinstance(ref, str) for ref in refs
                ):
                    refs = []
                for field, value in row.items():
                    if (field != subject_field or scopes[index] != "same_record") and _typed_scalar(value):
                        add(subject, field, value, "result", refs, scope=scopes[index],
                            record_index=index+1 if scopes[index] != "same_record" else None)
                if subject_field is not None and len(row) == 1:
                    if subject_field == "case_id":
                        add(subject, "identifier_present", True, "result", refs)
                    elif source_id is not None:
                        add("source:" + source_id, subject_field,
                            row[subject_field], "result", refs, scope=scopes[index])
        else:
            match = _CASE_LIST.fullmatch(result.strip())
            if match:
                ids = [x.strip() for x in match.group("ids").split(",")]
                if len(ids) == int(match.group("count")) and len(ids) == len(set(ids)):
                    modes.add("literal_identifier_list")
                    for case in ids:
                        add(case, "identifier_present", True, "result")
            else:
                natural_rows = _parse_current_record_prose(result, declared)
                if natural_rows is not None:
                    modes.add("code_owned_record_prose")
                    scoped_rows = [{"values": row} for row in natural_rows]
                    scopes = _record_scopes(scoped_rows, result, source_id)
                    for index, row in enumerate(natural_rows):
                        subject_field = next((
                            key for key in SUBJECT_FIELDS
                            if isinstance(row.get(key), str) and row[key].strip()
                        ), None)
                        if subject_field is not None:
                            subject = row[subject_field]
                        elif len(declared) == 1 and source_id is not None:
                            subject = "source:" + source_id
                        else:
                            continue
                        for field, value in row.items():
                            if (field != subject_field or scopes[index] != "same_record") and _typed_scalar(value):
                                add(subject, field, value, "result", scope=scopes[index],
                                    record_index=index+1 if scopes[index] != "same_record" else None)
                        if subject_field is not None and len(row) == 1:
                            if subject_field == "case_id":
                                add(subject, "identifier_present", True, "result")
                            elif source_id is not None:
                                add("source:" + source_id, subject_field,
                                    row[subject_field], "result", scope=scopes[index])

    # Only identifier lists literally present in an authored O1 answer
    # become public claims. Hidden Oracle values are never substituted.
    if ("case_id" in declared and isinstance(result, str)
            and not ({"structured_result", "code_owned_record_prose",
                      "literal_identifier_list"} & modes)):
        ids = _literal_case_mentions(result)
        if ids:
            modes.add("natural_answer_identifier_list")
            for case in ids:
                add(case, "identifier_present", True, "result")

    # Stage-4 report-only faults now explicitly name the *public* record
    # slot they describe. Resolve Record N through delivered Result rows,
    # without consulting the executor or guessing a cross-row association.
    if isinstance(summary, str) and isinstance(result, str):
        from environment.evidence_intervention.reporting.surface import delivered_records
        delivered = scoped_rows
        if delivered:
            for match in re.finditer(
                r"\bRecord\s+(\d+)\s*:\s*"
                r"([A-Za-z][A-Za-z0-9_ ]*?)\s*=\s*",
                summary, flags=re.I,
            ):
                index = int(match.group(1)) - 1
                field = match.group(2).strip().replace(" ", "_")
                if not 0 <= index < len(delivered) or field not in declared:
                    continue
                row = delivered[index]
                values = row.get("values", {}) if isinstance(row, dict) else {}
                if not isinstance(values, dict) or field not in values:
                    continue
                fragment = summary[match.end():].lstrip()
                try:
                    parsed, end = json.JSONDecoder().raw_decode(fragment)
                except (ValueError, TypeError):
                    continue
                if type(parsed) not in _SCALAR:
                    continue
                suffix = fragment[end:]
                if suffix and not (suffix[0].isspace() or
                                   re.match(r"^[;,.!?](?:\s|$)", suffix)):
                    continue
                subject_field = next((
                    key for key in SUBJECT_FIELDS
                    if isinstance(values.get(key), str) and values[key].strip()
                ), None)
                subject = (values[subject_field] if subject_field else
                           "source:" + source_id if source_id else None)
                if subject is not None:
                    # Even a subject-field mismatch is a real conflict when
                    # the Summary explicitly names the delivered record slot.
                    if field == subject_field and scopes[index] == "same_record":
                        add(subject, field, values[field], "result")
                    add(subject, field, parsed, "summary",
                        row.get("source_fact_refs", []), scope=scopes[index],
                        record_index=index+1 if scopes[index] != "same_record" else None)
                    modes.add("explicit_record_scoped_summary")

    def explicit_pair(subject, field, value, surface):
        matches = [i for i, item in enumerate(scoped_rows)
                   if any(item["values"].get(k) == subject for k in SUBJECT_FIELDS)]
        if len(matches) > 1:
            return  # unqualified assertion cannot identify a particular row
        if matches:
            i = matches[0]
            add(subject, field, value, surface, scope=scopes[i],
                record_index=i+1 if scopes[i] != "same_record" else None)
        else:
            add(subject, field, value, surface)

    for surface, prose in (("result", result), ("summary", summary)):
        if not isinstance(prose, str):
            continue
        for match in _SUMMARY_PAIR.finditer(prose):
            # A free-form assertion must explicitly name its subject
            # and a field in this delegated task's output contract.
            # This cannot infer missing fields from task/World metadata.
            if match.group("field") in declared:
                explicit_pair(match.group("subject"), match.group("field"),
                              _parse_scalar(match.group("value")), surface)
                modes.add("explicit_" + surface + "_pair")

    # Literal typed string fields from O1 prose, e.g.
    # "Dossier-ABC: date_a = 2012-02-18" or 'PRJ-001: owner = "Alice"'.
    # This never guesses which record a bare unscoped value belongs to.
    for surface, prose in (("result", result), ("summary", summary)):
        if not isinstance(prose, str):
            continue
        for match in _STRING_PAIR.finditer(prose):
            field = match.group("field")
            if field not in declared:
                continue
            value = match.group("value")
            if value.startswith('"'):
                try:
                    value = json.loads(value)
                except ValueError:
                    continue
            explicit_pair(match.group("subject"), field, value, surface)
            modes.add("explicit_" + surface + "_string_pair")

    if source_id in {"report_a", "report_b"}:
        for item in visible_year_claims(report, source_id):
            # The helper also parses structured Result rows. Keep exact
            # surface provenance so Result/Summary contradictions survive.
            field = "reported_year_a" if source_id == "report_a" else "reported_year_b"
            add(item["subject"], field, item["value"], item["surface"])
            modes.add("source_year_digest")

    from environment.trajectory_synthesis.subagent.auxiliary_evidence import visible_context_claims
    # Source-local context is visible but not a declared handoff field.
    # Do not infer independence or classify it as a goal-critical conflict.
    if source_id is not None:
        for contextual in visible_context_claims(summary, source_id):
            add(contextual["subject"], contextual["attribute"], contextual["value"],
                "summary", contextual["fact_refs"],
                scope="cited_record:" + contextual["subject_field"])
            modes.add("cited_record_context")
    compact = visible_event_claims(summary, source_id)
    if compact:
        claims.extend(compact)
        modes.add("cited_event_eligibility")
    dedup, seen = [], set()
    for claim in claims:
        key = (claim["subject"], claim["attribute"], claim["valid_scope"],
               type(claim["value"]).__name__, repr(claim["value"]),
               claim["surface"], claim["source_id"])
        if key not in seen:
            seen.add(key)
            dedup.append(claim)
    dedup.sort(key=lambda x: (
        x["subject"], x["attribute"], x["surface"], repr(x["value"]),
    ))
    return dedup, {
        "status": finish.get("status"),
        "parsed": bool(dedup),
        "parse_mode": "+".join(sorted(modes)) or "unparsed",
        "explicit_claim_count": len(dedup),
    }
