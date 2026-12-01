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


def typed_contextual_evidence_plan(plan, seed, ordinal):
    """Freeze one typed profile per subject type, independently of eligibility."""
    from environment.schema import digest
    from environment.typed_evidence import POLICY as typed_policy, PROFILES
    result = contextual_evidence_plan(plan)
    names = sorted(PROFILES)
    profiles = {field: names[int(digest(seed, ordinal, field, "context-profile")[:12],16) % len(names)]
                for field in SUBJECT_FIELDS}
    result["policy"] = typed_policy
    result["profiles"] = profiles
    for config in result["sources"].values():
        config.pop("fields")
        config.pop("local_constraint")
        config["profiles"] = {f: profiles[f] for f in config["subject_fields"]}
    for edge in result["relations"]:
        profile = PROFILES[profiles[edge["subject_field"]]]
        edge["comparison"] = {"field": profile["shared"], "op": "eq"}
        edge["dependency"] = {"parent_field": profile["reference"][0], "child_field": profile["reference"][1]}
        edge["joint"] = {"parent_field": profile["joint"][0], "child_field": profile["joint"][0],
                         "op": profile["joint"][1], "child_result_field": profile["joint"][2]}
    return result


def frozen_contextual_evidence_plan(spec):
    plan = spec["macro_plan"]
    policy = plan.get("contextual_evidence_plan",{}).get("policy")
    from environment.typed_evidence import POLICY as typed_policy
    if policy == typed_policy:
        return typed_contextual_evidence_plan(plan,spec["seed"],spec["ordinal"])
    return contextual_evidence_plan(plan)
