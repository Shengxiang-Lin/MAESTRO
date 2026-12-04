"""Bounded, literal source-record context in the existing public Summary.

No goal role, fault label, hidden provenance origin or private plan is rendered.
The contextual schema describes the catalog record, not required goal fields.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import json
import re
from environment import typed_evidence as typed

MAX_RECORDS_PER_MACRO = 4
# Retired format markers: reject rather than silently reinterpret old reports.
HEADER = ("Catalog record fields: catalog_section, catalog_revision, document_pages, indexed_pages. "
          "Indexed pages must not exceed document pages. "
          "An unavailable field is recorded as null. Referenced revision denotes the cited "
          "parent record's revision; combined indexed pages is the sum of the two cited records.")
PREFIX = "Catalog record: "
NOTE = "Catalog revision note: "
TYPED_HEADER = "Evidence record fields and relation contracts: "
TYPED_RECORD = "Evidence record: "
TYPED_NOTE = "Evidence record note: "
TYPED_RELATION = "Evidence relation: "
_FIELD = r"[A-Za-z_][A-Za-z0-9_]*"
_CITATION = r"[A-Za-z0-9_.-]+:[A-Za-z0-9_.-]+"
_DECODER = json.JSONDecoder()
REF = re.compile(r"^[A-Za-z0-9_.-]+:[A-Za-z0-9_.-]+$")
FIELDS_IN_QUESTION = re.compile(r"\b(catalog(?:ue)?|indexed pages?|document pages?|page counts?|revision|catalog_section|catalog_revision|indexed_pages|document_pages|referenced_revision|combined_indexed_pages)\b", re.I)


def record_key(c):
    return c["source_fact_ref"], c["subject_field"]


def _public_record(c):
    return {k: deepcopy(c[k]) for k in ("subject_field", "subject", "source_fact_ref",
                                        "values", "reference_relations", "profile") if k in c}


def selected_public_context(scene, execution):
    """Reserve slots for real parent/child pairs before standalone records.

    Both endpoints must be selected through actual direct acquisitions;
    only earlier direct parents may supply a reference. No parent values
    are copied into a child's report as separate corroborating observations.
    """
    if not scene["problem_spec"]["macro_plan"].get("contextual_evidence_plan"):
        return {}
    if FIELDS_IN_QUESTION.search(scene.get("question", "")):
        return {}
    from environment.task_construction.execution.contextual_evidence import acquired_context
    records = acquired_context(scene, execution)
    tasks = {t["task_id"]: t for t in scene["macro_graph"]["tasks"]}
    order = [tid for wave in scene["macro_graph"]["reference_waves"] for tid in wave]
    chosen = defaultdict(dict)
    # The evidence acquisition contract, not the position in the lifecycle,
    # determines reportable context. A source-free task has no new direct
    # acquisition and cannot acquire extra facts merely by being terminal.
    by_task = {tid: {record_key(c): c for c in info["selected"]}
               for tid, info in records.items()}
    def room(tid, key):
        return key in chosen[tid] or len(chosen[tid]) < MAX_RECORDS_PER_MACRO
    for tid in order:
        for key, child in sorted(by_task.get(tid, {}).items()):
            for rel in child["reference_relations"]:
                pk = rel["parent_fact_ref"], child["subject_field"]
                for ptid in tasks[tid]["depends_on"]:
                    parent = by_task.get(ptid, {}).get(pk)
                    if (parent and parent["subject"] == child["subject"]
                            and parent["observation_origin_id"] != child["observation_origin_id"]
                            and room(tid, key) and room(ptid, pk)):
                        chosen[ptid][pk] = parent
                        chosen[tid][key] = child
    for tid in order:
        for key, record in sorted(by_task.get(tid, {}).items()):
            if room(tid, key):
                chosen[tid][key] = record
    output = {}
    for tid in order:
        if not chosen[tid]:
            continue
        rows = []
        for key, c in sorted(chosen[tid].items()):
            row = _public_record(c)
            row["reference_relations"] = [rel for rel in row["reference_relations"]
                if any((rel["parent_fact_ref"], row["subject_field"]) in chosen[ptid]
                       for ptid in tasks[tid]["depends_on"])]
            rows.append(row)
        output[tid] = rows
    return output


def _dump(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _attributes(values):
    """Keep literal typed values; prose separators never enter their encoding."""
    return "; ".join(f"{field}={_dump(value)}" for field, value in sorted(values.items()))


def _read_attributes(text):
    """Read exact key/value clauses without splitting quoted strings or arrays."""
    result = {}
    pos = 0
    while pos < len(text):
        match = re.match(_FIELD + "=", text[pos:])
        if not match:
            raise ValueError("invalid_evidence_attribute")
        field = match.group()[:-1]
        if field in result:
            raise ValueError("duplicate_evidence_attribute")
        value, pos = _DECODER.raw_decode(text, pos + len(match.group()))
        result[field] = value
        if pos == len(text):
            return result
        if text[pos:pos + 2] != "; ":
            raise ValueError("invalid_evidence_attribute_separator")
        pos += 2
    raise ValueError("empty_or_trailing_evidence_attribute")


def _header(records):
    # Rules are still explicit to the policy and tied to the same public
    # schema; do not replace a verifiable constraint with hidden metadata.
    parts = ["null = unavailable declared field; shared fields must agree for the same subject"]
    for name, profile in typed.public_contract(c["profile"] for c in records).items():
        fields = ", ".join(f"{f}:{k}" for f, k in sorted(profile["types"].items()))
        left, op, right = profile["local"]
        relation = {"le": "<=", "subset": "subset of"}[op]
        field, reference = profile["reference"]
        operand, operation, joint, kind = profile["joint"]
        parts.append(f"{name} [{fields}]: {left} {relation} {right}; "
                     f"{reference} = cited parent's {field}; "
                     f"{joint}:{kind} = {operation} of the two cited {operand} values")
    native = sorted({f for c in records for f in c["values"] if f in typed.NATIVE_TYPES})
    if native:
        parts.append("Additional fields: " + ", ".join(f"{f}:{typed.NATIVE_TYPES[f]}" for f in native))
    return TYPED_HEADER + ". ".join(parts) + "."


def render_catalog(records, notes=None):
    """Render concise, source-cited statements rather than nested JSON records.

    The note is a separate public assertion, not expendable duplication:
    I2 changes that assertion while preserving the original source record.
    """
    if not records:
        return ""
    if not all("profile" in c for c in records):
        raise ValueError("unsupported_context_record_regenerate_report")
    notes = notes if notes is not None else [
        {"source_fact_ref": c["source_fact_ref"], "subject_field": c["subject_field"],
         "values": {f: deepcopy(c["values"][f]) for f in typed.note_fields(c)}} for c in records]
    lines = [_header(records)]
    for c in records:
        key = c["source_fact_ref"] + " " + c["subject_field"]
        lines.append(TYPED_RECORD + key + "=" + _dump(c["subject"]) +
                     " (" + c["profile"] + "); " + _attributes(c["values"]))
        for rel in c["reference_relations"]:
            # Parent source is a deterministic component of its cited fact
            # reference, so it need not appear twice in the public surface.
            fields = {k: v for k, v in rel.items()
                      if k not in {"parent_fact_ref", "parent_source"}}
            lines.append(TYPED_RELATION + key + " -> " + rel["parent_fact_ref"]
                         + "; " + _attributes(fields))
    for note in notes:
        lines.append(TYPED_NOTE + note["source_fact_ref"] + " " + note["subject_field"]
                     + "; " + _attributes(note["values"]))
    return "\n".join(lines)


def _ref(value):
    return isinstance(value, str) and bool(REF.fullmatch(value))


def parse_catalog(summary):
    """Parse an exact, explicit public block; abstain on ambiguity or malformed rows."""
    if not isinstance(summary, str):
        return None
    lines = summary.splitlines()
    if any(line.startswith((HEADER, PREFIX, NOTE)) for line in lines):
        return None
    return _parse_typed(lines)


def validate_catalog_publication(report, expected):
    summary = report["finish_result"]["summary"]
    marker = report.get("report_authoring", {}).get("catalog_records_published")
    parsed = parse_catalog(summary)
    if marker is None and not any(x in summary for x in (HEADER, PREFIX, NOTE, TYPED_HEADER, TYPED_RECORD, TYPED_NOTE, TYPED_RELATION)):
        return
    if (type(marker) is not int or marker != len(expected) or marker < 1
            or report.get("catalog_records") != expected or not parsed
            or parsed["records"] != expected or summary.splitlines()[-len(render_catalog(expected).splitlines()):]
                != render_catalog(expected).splitlines()):
        raise ValueError("trusted_main_catalog_context_drift:" + report["macro_task_id"])


def _parse_typed(lines):
    starts = [i for i,line in enumerate(lines) if line.startswith(TYPED_HEADER)]
    if len(starts) != 1:
        return None
    start = starts[0]
    records,notes = [],[]
    by_record = {}
    try:
        for line in lines[start+1:]:
            if line.startswith(TYPED_RECORD):
                payload = line[len(TYPED_RECORD):]
                match = re.match(r"(" + _CITATION + r") (" + _FIELD + r")=", payload)
                if not match:
                    return None
                ref, field = match.groups()
                subject, pos = _DECODER.raw_decode(payload, match.end())
                profile = re.match(r" \((" + _FIELD + r")\); ", payload[pos:])
                if not profile:
                    return None
                row = {"source_fact_ref": ref, "subject_field": field, "subject": subject,
                       "profile": profile.group(1),
                       "values": _read_attributes(payload[pos+profile.end():]),
                       "reference_relations": []}
                if record_key(row) in by_record:
                    return None
                by_record[record_key(row)] = row
                records.append(row)
            elif line.startswith(TYPED_RELATION):
                payload = line[len(TYPED_RELATION):]
                match = re.match(r"(" + _CITATION + r") (" + _FIELD + r") -> (" + _CITATION + r"); ", payload)
                if not match:
                    return None
                ref, field, parent = match.groups()
                attrs = _read_attributes(payload[match.end():])
                if {"parent_source", "parent_fact_ref"} & set(attrs):
                    return None
                by_record[(ref,field)]["reference_relations"].append({
                    "parent_source": parent.split(":",1)[0], "parent_fact_ref": parent, **attrs})
            elif line.startswith(TYPED_NOTE):
                payload = line[len(TYPED_NOTE):]
                match = re.match(r"(" + _CITATION + r") (" + _FIELD + r"); ", payload)
                if not match:
                    return None
                ref, field = match.groups()
                notes.append({"source_fact_ref": ref, "subject_field": field,
                              "values": _read_attributes(payload[match.end():])})
            else:
                return None
        if not records or len(records)>MAX_RECORDS_PER_MACRO or not all(typed.valid_record(c,_ref) for c in records):
            return None
        keys = [record_key(c) for c in records]
        if len(set(keys)) != len(keys) or len(notes)!=len(keys):
            return None
        by_key = {record_key(c): c for c in records}
        if len({record_key(n) for n in notes})!=len(keys):
            return None
        for n in notes:
            if set(n)!={"source_fact_ref","subject_field","values"} or record_key(n) not in by_key or not isinstance(n["values"],dict):
                return None
            row=by_key[record_key(n)]
            if set(n["values"])!=set(typed.note_fields(row)) or any(
                    not typed.value_type(v,typed.field_types(row)[f]) for f,v in n["values"].items()):
                return None
        # Exact round trip protects rules, record order and citation scope.
        # In particular a report cannot redefine a constraint to excuse an
        # inconsistent value, add a duplicate assertion or hide extra text.
        if lines[start:] != render_catalog(records,notes).splitlines():
            return None
    except (ValueError,TypeError,KeyError,AttributeError,OverflowError,RecursionError):
        return None
    return {"records":records,"notes":notes}
