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

FIELDS = ("catalog_section", "catalog_revision", "document_pages", "indexed_pages")
MAX_RECORDS_PER_MACRO = 4
HEADER = ("Catalog record fields: catalog_section, catalog_revision, document_pages, indexed_pages. "
          "Indexed pages must not exceed document pages. "
          "An unavailable field is recorded as null. Referenced revision denotes the cited "
          "parent record's revision; combined indexed pages is the sum of the two cited records.")
PREFIX = "Catalog record: "
NOTE = "Catalog revision note: "
TYPED_HEADER = "Evidence record fields and relation contracts: "
TYPED_RECORD = "Evidence record: "
TYPED_NOTE = "Evidence record note: "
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
    if (scene["problem_spec"]["macro_plan"]["contextual_evidence_plan"]["policy"] != typed.POLICY
            and FIELDS_IN_QUESTION.search(scene.get("question", ""))):
        return {}
    from environment.generate_question.execution.contextual_evidence import acquired_context
    records = acquired_context(scene, execution)
    tasks = {t["task_id"]: t for t in scene["macro_graph"]["tasks"]}
    order = [tid for wave in scene["macro_graph"]["reference_waves"] for tid in wave]
    terminal = scene["macro_graph"]["terminal_task_id"]
    chosen = defaultdict(dict)
    by_task = {tid: {record_key(c): c for c in info["selected"]}
               for tid, info in records.items() if tid != terminal}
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


def render_catalog(records, notes=None):
    if not records:
        return ""
    if all("profile" in c for c in records):
        notes = notes if notes is not None else [
            {"source_fact_ref": c["source_fact_ref"], "subject_field": c["subject_field"],
             "values": {f: deepcopy(c["values"][f]) for f in typed.note_fields(c)}} for c in records]
        header = {"profiles": typed.public_contract(c["profile"] for c in records),
                  "native_types": {f: typed.NATIVE_TYPES[f] for c in records for f in c["values"] if f in typed.NATIVE_TYPES},
                  "missing": "null denotes an unavailable declared field",
                  "shared_fields": "equal values for the same subject in the cited source records",
                  "reference": "copy the named attribute from the cited parent record",
                  "joint": "apply the declared operation to the two cited record values"}
        return "\n".join([TYPED_HEADER + _dump(header), *[TYPED_RECORD + _dump(c) for c in records],
                          *[TYPED_NOTE + _dump(n) for n in notes]])
    notes = notes if notes is not None else [
        {"source_fact_ref": c["source_fact_ref"], "subject_field": c["subject_field"],
         "catalog_revision": c["values"]["catalog_revision"]} for c in records]
    return "\n".join([HEADER, *[PREFIX + _dump(c) for c in records],
                       *[NOTE + _dump(note) for note in notes]])


def _ref(value):
    return isinstance(value, str) and bool(REF.fullmatch(value))


def _scalar(field, value):
    if value is None:
        return True
    if field == "catalog_section":
        return isinstance(value, str) and bool(value.strip()) and len(value) <= 120
    return type(value) is int and 0 <= value <= 1000000


def _valid_record(c):
    if not isinstance(c, dict) or set(c) != {"subject_field", "subject", "source_fact_ref", "values", "reference_relations"}:
        return False
    if (c["subject_field"] not in {"project_id", "event_id"} or not isinstance(c["subject"], str)
            or not c["subject"] or not _ref(c["source_fact_ref"]) or not isinstance(c["values"], dict)
            or set(c["values"]) != set(FIELDS) or not all(_scalar(k,v) for k,v in c["values"].items())
            or not isinstance(c["reference_relations"], list)):
        return False
    seen = set()
    for rel in c["reference_relations"]:
        if (not isinstance(rel, dict) or set(rel) != {"parent_source", "parent_fact_ref",
                                                      "referenced_revision", "combined_indexed_pages"}
                or not _ref(rel["parent_fact_ref"]) or rel["parent_source"] != rel["parent_fact_ref"].split(":")[0]
                or rel["parent_source"] == c["source_fact_ref"].split(":")[0]
                or rel["parent_fact_ref"] in seen
                or not _scalar("referenced_revision", rel["referenced_revision"])
                or not _scalar("combined_indexed_pages", rel["combined_indexed_pages"])):
            return False
        seen.add(rel["parent_fact_ref"])
    return True


def parse_catalog(summary):
    """Parse an exact, explicit public block; abstain on ambiguity or malformed rows."""
    if not isinstance(summary, str):
        return None
    lines = summary.splitlines()
    if any(line.startswith(TYPED_HEADER) for line in lines):
        return _parse_typed(lines)
    if HEADER not in lines or lines.count(HEADER) != 1:
        return None
    start = lines.index(HEADER)
    records, notes = [], []
    try:
        for line in lines[start+1:]:
            if line.startswith(PREFIX):
                records.append(json.loads(line[len(PREFIX):]))
            elif line.startswith(NOTE):
                notes.append(json.loads(line[len(NOTE):]))
            else:
                return None
    except (ValueError, TypeError):
        return None
    if not records or len(records) > MAX_RECORDS_PER_MACRO or not all(_valid_record(c) for c in records):
        return None
    keys = [record_key(c) for c in records]
    if len(set(keys)) != len(keys):
        return None
    if (len(notes) != len(keys) or any(not isinstance(n, dict)
            or set(n) != {"source_fact_ref", "subject_field", "catalog_revision"}
            or not _ref(n["source_fact_ref"]) or n["subject_field"] not in {"project_id", "event_id"}
            or not _scalar("catalog_revision", n["catalog_revision"]) for n in notes)
            or set(map(record_key, notes)) != set(keys)):
        return None
    return {"records": records, "notes": notes}


def validate_catalog_publication(report, expected):
    summary = report["finish_result"]["summary"]
    marker = report.get("report_authoring", {}).get("catalog_records_published")
    parsed = parse_catalog(summary)
    if marker is None and HEADER not in summary and TYPED_HEADER not in summary:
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
    try:
        for line in lines[start+1:]:
            if line.startswith(TYPED_RECORD):
                records.append(json.loads(line[len(TYPED_RECORD):]))
            elif line.startswith(TYPED_NOTE):
                notes.append(json.loads(line[len(TYPED_NOTE):]))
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
        # Exact public rule declaration: a perturbed report cannot rewrite
        # its constraint or required types to excuse an inconsistent value.
        if lines[start] != render_catalog(records,notes).splitlines()[0]:
            return None
    except (ValueError,TypeError,KeyError,AttributeError):
        return None
    return {"records":records,"notes":notes}
