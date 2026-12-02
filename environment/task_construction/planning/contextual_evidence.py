"""Freeze record relationships directly from one evidence profile contract."""
from __future__ import annotations

POLICY = "relational_record_context"
SUBJECT_FIELDS = ("project_id", "event_id")
FIELDS = {"catalog_section": "str", "catalog_revision": "int",
          "document_pages": "int", "indexed_pages": "int"}
_CONTEXT_SOURCES = {"entity_index", "project_ref", "event_ledger",
                    "event_ref", "link_a", "link_b"}


def _compose(plan, profiles=None, *, excluded_sources=()):
    """One source/dependency traversal for both persisted record formats."""
    from environment.typed_evidence import POLICY as typed_policy, PROFILES
    schemas = plan["source_schemas"]
    tasks = {t["macro_id"]: t for t in plan["macro_tasks"]}
    sources = {}
    for sid, schema in sorted(schemas.items()):
        subject_fields = [f for f in SUBJECT_FIELDS if f in schema]
        if sid not in _CONTEXT_SOURCES or sid in excluded_sources or not subject_fields:
            continue
        config = {"subject_fields": subject_fields}
        if profiles is None:
            config.update(fields=dict(FIELDS), local_constraint={
                "left": "indexed_pages", "op": "le", "right": "document_pages"})
        else:
            config["profiles"] = {f: profiles[f] for f in subject_fields}
        sources[sid] = config
    edges = []
    for task in tasks.values():
        for parent_id in task["depends_on"]:
            for left in tasks[parent_id]["source_scope"]:
                for right in task["source_scope"]:
                    if left not in sources or right not in sources or left == right:
                        continue
                    common = set(sources[left]["subject_fields"]) & set(sources[right]["subject_fields"])
                    for field in sorted(common):
                        if profiles is None:
                            shared, reference, joint = ("catalog_section",
                                ("catalog_revision", "referenced_revision"),
                                ("indexed_pages", "sum", "combined_indexed_pages"))
                        else:
                            profile = PROFILES[profiles[field]]
                            shared, reference, joint = profile["shared"], profile["reference"], profile["joint"]
                        edges.append({
                            "parent_macro_id": parent_id, "child_macro_id": task["macro_id"],
                            "parent_source": left, "child_source": right, "subject_field": field,
                            "comparison": {"field": shared, "op": "eq"},
                            "dependency": {"parent_field": reference[0], "child_field": reference[1]},
                            "joint": {"parent_field": joint[0], "child_field": joint[0],
                                      "op": joint[1], "child_result_field": joint[2]},
                        })
    return {"policy": POLICY if profiles is None else typed_policy,
            **({"profiles": profiles} if profiles is not None else {}),
            "sources": sources, "relations": edges}


def contextual_evidence_plan(plan):
    """Historical serialized profile; no separate graph-building pipeline."""
    return _compose(plan)


def typed_contextual_evidence_plan(plan, seed, ordinal):
    """Current typed profiles, sampled independently of goal eligibility."""
    from environment.schema import digest
    from environment.typed_evidence import PROFILES
    names = sorted(PROFILES)
    profiles = {field: names[int(digest(seed, ordinal, field, "context-profile")[:12], 16) % len(names)]
                for field in SUBJECT_FIELDS}
    # A deterministic portion of fresh event-year scenes exercises
    # native-only assertions at BOTH necessary event endpoints. Retain
    # supplemental profiles elsewhere until native coverage is measured.
    # This changes the evidence inventory, not the execution or fault API.
    from .task_plan import EVENT_VALUE_DIVERSITY
    excluded = ({"event_ledger", "event_ref"}
                if plan.get("event_value_policy") == EVENT_VALUE_DIVERSITY
                and int(digest(seed, ordinal, "native-event-surface")[:12], 16) % 3 == 0
                else ())
    return _compose(plan, profiles, excluded_sources=excluded)


def frozen_contextual_evidence_plan(spec):
    plan = spec["macro_plan"]
    policy = plan.get("contextual_evidence_plan", {}).get("policy")
    from environment.typed_evidence import POLICY as typed_policy
    if policy == typed_policy:
        return typed_contextual_evidence_plan(plan, spec["seed"], spec["ordinal"])
    return contextual_evidence_plan(plan)
