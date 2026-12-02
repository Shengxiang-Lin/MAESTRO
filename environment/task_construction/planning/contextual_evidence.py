"""Freeze record relationships directly from one evidence profile contract."""
from __future__ import annotations

SUBJECT_FIELDS = ("project_id", "event_id")
_CONTEXT_SOURCES = {"entity_index", "project_ref", "event_ledger",
                    "event_ref", "link_a", "link_b"}


def _compose(plan, profiles, *, excluded_sources=()):
    """Compose the current typed source and dependency contracts."""
    from environment.typed_evidence import POLICY as typed_policy, PROFILES
    schemas = plan["source_schemas"]
    tasks = {t["macro_id"]: t for t in plan["macro_tasks"]}
    sources = {}
    for sid, schema in sorted(schemas.items()):
        subject_fields = [f for f in SUBJECT_FIELDS if f in schema]
        if sid not in _CONTEXT_SOURCES or sid in excluded_sources or not subject_fields:
            continue
        sources[sid] = {"subject_fields": subject_fields,
                        "profiles": {f: profiles[f] for f in subject_fields}}
    edges = []
    for task in tasks.values():
        for parent_id in task["depends_on"]:
            for left in tasks[parent_id]["source_scope"]:
                for right in task["source_scope"]:
                    if left not in sources or right not in sources or left == right:
                        continue
                    common = set(sources[left]["subject_fields"]) & set(sources[right]["subject_fields"])
                    for field in sorted(common):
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
    return {"policy": typed_policy, "profiles": profiles,
            "sources": sources, "relations": edges}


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
    return typed_contextual_evidence_plan(plan, spec["seed"], spec["ordinal"])

