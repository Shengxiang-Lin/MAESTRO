"""Initial reference acquisition with no pre-acquisition clue disclosure."""
from __future__ import annotations

import copy

from environment.schema import digest

POLICY = "deferred_reference_observation"
TAG_FIELDS = ("item_tag", "collection_tag")
TAG_SUBJECT = "tag_group_id"


def source_schema():
    return {TAG_SUBJECT: "str", **{field: "str" for field in TAG_FIELDS}}


def candidate_schema():
    """Independent candidate index rows carry the same group-level attributes."""
    return {"case_id": "str", "cue": "str", **source_schema()}


def tag_values(reference, clue):
    """Two co-observed tags from the same label vocabulary.

    The user-selected identification criterion determines which one is the
    match key. The other is an observed attribute, not a fault label.
    """
    selected = reference["match_field"]
    return {field: clue["value"] if field == selected else clue["alternative"]
            for field in TAG_FIELDS}


def group_observation(reference, clue, observed_value, *, seed, ordinal):
    """Materialize the common label-group identity and its native attributes.

    Group identity is derived from the observed classification, never the
    target case or a candidate's private entity ID. Multiple dossiers may
    share the group. The companion tag is constant across the candidate
    groups in a scene, so it cannot replace the requested discriminator.
    Separate source rows are still distinct observations.
    """
    selected = reference["match_field"]
    values = tag_values(reference, clue)
    values[selected] = observed_value
    return {TAG_SUBJECT: "TAG-" + digest(
        seed, ordinal, reference["clue_source_id"], observed_value,
        "label-group-identity")[:16].upper(), **values}


def public_identification_criteria(references):
    """Name resource-specific criteria without their observed values."""
    criteria = [r["modality"] + " " + r["match_field"].replace("_", " ")
                for r in references]
    return "Use the " + " and ".join(criteria) + " together with the reference notes to identify the record."


def choose_references(plan, sources, *, seed, ordinal):
    """Choose distinct media resources within the frozen macro budget."""
    budget = plan.get("macro_task_range")
    remaining = budget[1] - len(plan["macro_tasks"]) if budget else 0
    if remaining <= 0:
        return []
    candidates = []
    for source in sources:
        sid = source["source_id"]
        if sid not in plan["clues"] or source["modality"] not in {"image", "audio", "video"}:
            continue
        value = str(plan["clues"][sid]["value"]).casefold()
        if any(str(other["value"]).casefold() == value
               for key, other in plan["clues"].items() if key != sid):
            continue
        candidates.append(source)
    distinct = {}
    for row in sorted(candidates, key=lambda row: digest(
            seed, ordinal, row["source_id"], "initial-reference-acquisition")):
        distinct.setdefault(row["modality"], row)
    capacity = min(remaining, len(distinct))
    if capacity == 0:
        return []
    count = 1 + int(digest(seed, ordinal, "initial-reference-count")[:12], 16) % capacity
    return [
        {"policy": POLICY, "clue_source_id": row["source_id"],
         "source_id": "reference_" + row["modality"],
         "macro_id": "R" + str(index + 1), "modality": row["modality"],
         "match_field": TAG_FIELDS[int(digest(
             seed, ordinal, row["source_id"], "reference-identification-criterion")[:12], 16) % len(TAG_FIELDS)]}
        for index, row in enumerate(list(distinct.values())[:count])
    ]


def source_role(reference):
    return {"source_id": reference["source_id"], "modality": reference["modality"],
            "title": "Supplied reference " + reference["modality"],
            "purpose": "Read the requested identifying tag from the supplied reference resource and retain observed context",
            "access_mode": "browse"}


def resource_handle(reference):
    return {"type": reference["modality"], "id": reference["source_id"],
            "path": "workspace://" + reference["source_id"]}


def add_reference_dependencies(plan, references):
    """Add independent acquisition roots, binding each to its actual consumer."""
    tasks = copy.deepcopy(plan["macro_tasks"])
    roots = []
    used = {t["macro_id"] for t in tasks}
    for reference in references:
        mid, sid = reference["macro_id"], reference["source_id"]
        targets = [t for t in tasks if t["operation"] == "match_clues"
                   and reference["clue_source_id"] in t["source_scope"]]
        if len(targets) != 1 or mid in used:
            raise ValueError("reference_acquisition_owner_not_unique")
        used.add(mid)
        target = targets[0]
        field = reference["match_field"]
        target["depends_on"].append(mid)
        target["input_contract"][mid] = {field: "str"}
        description = "Read the " + field.replace("_", " ") + " in the supplied " + reference["modality"]
        roots.append({"macro_id": mid, "role": "discovery",
                      "operation": "observe_reference", "depends_on": [],
                      "input_contract": {}, "output_schema": {field: "str"},
                      "source_scope": [sid], "solver_template": "observe_reference",
                      "relation_need": description,
                      "evidence_plan": {"description": description,
                                        "source_observation_targets": {sid: 1}}})
    return [*roots, *tasks]
