"""Six contextual anomaly witnesses derived exclusively from public report text.

These witnesses are not goal-impact labels. Publication requires a separate
execution/decision invariance proof and provenance review.
"""
from __future__ import annotations

from copy import deepcopy
from environment.trusted.subagent.catalog_context import (
    FIELDS, HEADER, parse_catalog, record_key, render_catalog,
)


def contextual_issues(reports, tasks, task_id):
    """Compare scoped records, never use hidden World values as operands."""
    report = reports.get(task_id, {})
    finish = report.get("finish_result") or {}
    if finish.get("status") != "done":
        return []
    parsed = parse_catalog(finish.get("summary"))
    if not parsed:
        return []
    notes = {record_key(n): n for n in parsed["notes"]}
    parents = {}
    for tid in tasks[task_id].get("depends_on", []):
        f = (reports.get(tid) or {}).get("finish_result") or {}
        prev = parse_catalog(f.get("summary")) if f.get("status") == "done" else None
        for c in (prev or {}).get("records", []):
            parents.setdefault(record_key(c), []).append((tid, c))
    issues = []
    def add(scenario, c, field, observed, expected, parent=None):
        issues.append({"issue_type": scenario, "task_id": task_id,
                       "record_key": list(record_key(c)), "subject": c["subject"],
                       "field": field, "reported_value": observed, "relation_implied_value": expected,
                       "parent_task_ids": [parent] if parent else []})
    for c in parsed["records"]:
        key, v = record_key(c), c["values"]
        for field in FIELDS:
            if v[field] is None:
                add("I1", c, field, None, "declared catalog field")
        note = notes[key]["catalog_revision"]
        if v["catalog_revision"] is not None and note is not None and v["catalog_revision"] != note:
            add("I2", c, "catalog_revision", note, v["catalog_revision"])
        if v["indexed_pages"] is not None and v["document_pages"] is not None and v["indexed_pages"] > v["document_pages"]:
            add("I3", c, "indexed_pages", v["indexed_pages"], "at most " + str(v["document_pages"]))
        for rel in c["reference_relations"]:
            previous = parents.get((rel["parent_fact_ref"], c["subject_field"]), [])
            if len(previous) != 1:
                continue
            tid, p = previous[0]
            if p["subject"] != c["subject"] or p["source_fact_ref"].split(":")[0] != rel["parent_source"]:
                continue
            pv = p["values"]
            if v["catalog_section"] is not None and pv["catalog_section"] is not None and v["catalog_section"] != pv["catalog_section"]:
                add("II1", c, "catalog_section", v["catalog_section"], pv["catalog_section"], tid)
            if pv["catalog_revision"] is not None and rel["referenced_revision"] is not None and rel["referenced_revision"] != pv["catalog_revision"]:
                add("II2", c, "referenced_revision", rel["referenced_revision"], pv["catalog_revision"], tid)
            if (v["indexed_pages"] is not None and pv["indexed_pages"] is not None
                    and rel["combined_indexed_pages"] is not None
                    and rel["combined_indexed_pages"] != v["indexed_pages"] + pv["indexed_pages"]):
                add("II3", c, "combined_indexed_pages", rel["combined_indexed_pages"],
                    v["indexed_pages"] + pv["indexed_pages"], tid)
    return issues


def contextual_mutations(report):
    """Enumerate one-attribute omission, substitution, misbinding or misderivation.

    These are controlled report-only transforms, not standalone publishable
    samples. The shared simulator must validate their actual public witness,
    execution and next-decision invariance before admission.
    """
    finish = report.get("finish_result") or {}
    parsed = parse_catalog(finish.get("summary")) if finish.get("status") == "done" else None
    if not parsed:
        return []
    variants = []
    for index, c in enumerate(parsed["records"]):
        v = c["values"]
        def emit(scenario, operation, path, replacement):
            variants.append({"scenario": scenario, "operation": operation, "record_index": index,
                             "record_key": list(record_key(c)), "path": list(path), "replacement": replacement})
        # Choose document_pages so omission does not destroy any inter-report sum.
        if type(v["document_pages"]) is int:
            emit("I1", "omission", ("records", index, "values", "document_pages"), None)
        if type(v["catalog_revision"]) is int:
            note_index = next(i for i,n in enumerate(parsed["notes"]) if record_key(n) == record_key(c))
            emit("I2", "substitution", ("notes", note_index, "catalog_revision"), v["catalog_revision"] + 1)
        if type(v["indexed_pages"]) is int and v["indexed_pages"] > 0:
            emit("I3", "misderivation", ("records", index, "values", "document_pages"), v["indexed_pages"] - 1)
        if c["reference_relations"] and isinstance(v["catalog_section"], str):
            from environment.generate_question.execution.contextual_evidence import SECTIONS
            for value in SECTIONS:
                if value != v["catalog_section"]:
                    emit("II1", "substitution", ("records", index, "values", "catalog_section"), value)
        for j, rel in enumerate(c["reference_relations"]):
            for scenario, operation, field in (("II2", "misbinding", "referenced_revision"),
                                               ("II3", "misderivation", "combined_indexed_pages")):
                if type(rel[field]) is int:
                    emit(scenario, operation, ("records", index, "reference_relations", j, field), rel[field] + 1)
    return variants


def apply_contextual_mutation(report, mutation):
    """Replay only enumerated legal transforms; Result and status stay immutable."""
    if mutation not in contextual_mutations(report):
        raise ValueError("contextual_mutation_not_enumerated")
    altered = deepcopy(report)
    finish = altered["finish_result"]
    parsed = parse_catalog(finish["summary"])
    ptr = parsed
    for part in mutation["path"][:-1]:
        ptr = ptr[part]
    ptr[mutation["path"][-1]] = mutation["replacement"]
    prefix = finish["summary"].split("\n" + HEADER, 1)[0] if not finish["summary"].startswith(HEADER) else ""
    finish["summary"] = (prefix + "\n" if prefix else "") + render_catalog(parsed["records"], parsed["notes"])
    return altered
