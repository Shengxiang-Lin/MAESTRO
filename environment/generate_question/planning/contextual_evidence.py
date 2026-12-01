"""Freeze supplemental catalog evidence over existing source scopes and dependencies."""
from __future__ import annotations

POLICY = "relational_record_context"
SUBJECT_FIELDS = ("project_id", "event_id")
FIELDS = {"catalog_section": "str", "catalog_revision": "int",
          "document_pages": "int", "indexed_pages": "int"}


def contextual_evidence_plan(plan):
    """No new sources, Macro tasks or executable goal fields are authorized."""
    schemas = plan["source_schemas"]
    tasks = {t["macro_id"]: t for t in plan["macro_tasks"]}
    sources = {sid: {"subject_fields": [f for f in SUBJECT_FIELDS if f in schema],
                     "fields": dict(FIELDS),
                     "local_constraint": {"left": "indexed_pages", "op": "le",
                                          "right": "document_pages"}}
               for sid, schema in sorted(schemas.items())
               if sid in {"entity_index", "project_ref", "event_ledger", "event_ref", "link_a", "link_b"}
               and any(f in schema for f in SUBJECT_FIELDS)}
    edges = []
    for task in tasks.values():
        for parent_id in task["depends_on"]:
            for left in tasks[parent_id]["source_scope"]:
                for right in task["source_scope"]:
                    if left not in sources or right not in sources or left == right:
                        continue
                    for field in sorted(set(sources[left]["subject_fields"]) & set(sources[right]["subject_fields"])):
                        edges.append({"parent_macro_id": parent_id, "child_macro_id": task["macro_id"],
                                      "parent_source": left, "child_source": right, "subject_field": field,
                                      "comparison": {"field": "catalog_section", "op": "eq"},
                                      "dependency": {"parent_field": "catalog_revision", "child_field": "referenced_revision"},
                                      "joint": {"parent_field": "indexed_pages", "child_field": "indexed_pages",
                                                "op": "sum", "child_result_field": "combined_indexed_pages"}})
    return {"policy": POLICY, "sources": sources, "relations": edges}
