"""Private provenance veto for contextual evidence; never supply public operands."""
from __future__ import annotations

from ..inspection.contextual_issues import contextual_issues
from ..inspection.goal_support import native_event_assertions, public_delivery_refs
from environment.trajectory_synthesis.subagent.catalog_context import parse_catalog, record_key


def validate_context_acquisition(task, report, actual_rows, steps, sources, *, require_clean=True):
    """Private provenance veto, never a source of a missing public witness.

    A contextual record must be selected by the actual handoff and directly
    acquired by this task. Its citation/subject and relationship endpoints
    must correspond to that source record.
    """
    refs = public_delivery_refs(task, report, actual_rows, steps)
    return refs is not None and _validate_context_records(
        task, report, refs, sources, require_clean=require_clean)


def _validate_context_records(task, report, direct_refs, sources, *, require_clean):
    parsed = parse_catalog((report.get("finish_result") or {}).get("summary"))
    if not parsed:
        claims = native_event_assertions(report)
        if not claims:
            return False
        # Private source rows are used only to reject an unbound/forged
        # assertion. Never supply a missing value to the public proof.
        observations = {ref: o["values"] for sid in task["source_ids"] if sid in sources
                        for o in sources[sid]["observations"] for ref in o["fact_refs"]}
        for claim in claims:
            ref = claim["fact_refs"][0]
            row = observations.get(ref)
            field = claim["attribute"]
            if (ref not in direct_refs or row is None or row.get("event_id") != claim["subject"]
                    or field not in row or (require_clean and claim["value"] is None)
                    or (claim["value"] is not None and row[field] != claim["value"])):
                return False
        return True
    source_context = {record_key(c): c for sid in task["source_ids"] if sid in sources
                      for o in sources[sid]["observations"] for c in o.get("contextual_records", [])}
    for record in parsed["records"]:
        ref = record["source_fact_ref"]
        expected = source_context.get(record_key(record))
        if ref not in direct_refs or not expected or expected["subject"] != record["subject"]:
            return False
        if expected.get("profile") != record.get("profile") or set(expected["values"]) != set(record["values"]):
            return False
        if require_clean and expected["values"] != record["values"]:
            return False
        expected_links = {(x["parent_source"], x["parent_fact_ref"]): x for x in expected["reference_relations"]}
        for link in record["reference_relations"]:
            match = expected_links.get((link["parent_source"], link["parent_fact_ref"]))
            if (not match or set(match) != set(link) or match.get("shared_fields") != link.get("shared_fields")
                    or require_clean and match != link):
                return False
    if require_clean and contextual_issues({task["task_id"]: report}, {task["task_id"]: task}, task["task_id"]):
        return False
    return True
