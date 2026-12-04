"""Initial reference acquisition with no pre-acquisition clue disclosure."""
from __future__ import annotations

import copy

from environment.schema import digest

REFERENCE_SOURCE = "reference_media"
REFERENCE_MACRO = "M0"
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


def public_identification_criterion(reference):
    return "Use its " + reference["match_field"].replace("_", " ") + " together with the reference notes to identify the record."


def choose_reference(plan, sources, *, seed, ordinal):
    """Choose one media reference subject to the frozen total macro budget."""
    budget = plan.get("macro_task_range")
    if budget is None or len(plan["macro_tasks"]) >= budget[1]:
        return None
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
    if not candidates:
        return None
    source = min(candidates, key=lambda row: digest(
        seed, ordinal, row["source_id"], "initial-reference-acquisition"))
    return {"policy": POLICY, "clue_source_id": source["source_id"],
            "source_id": REFERENCE_SOURCE, "macro_id": REFERENCE_MACRO,
            "modality": source["modality"],
            "match_field": TAG_FIELDS[int(digest(seed, ordinal, "reference-identification-criterion")[:12], 16) % len(TAG_FIELDS)]}


def source_role(reference):
    return {"source_id": REFERENCE_SOURCE, "modality": reference["modality"],
            "title": "Supplied reference " + reference["modality"],
            "purpose": "Read the requested identifying tag from the supplied reference resource and retain observed context",
            "access_mode": "browse"}


def resource_handle(reference):
    return {"type": reference["modality"], "id": REFERENCE_SOURCE,
            "path": "workspace://" + REFERENCE_SOURCE}


def add_reference_dependency(plan, reference):
    """Return the original tasks plus one necessary typed upstream handoff."""
    tasks = copy.deepcopy(plan["macro_tasks"])
    target = [t for t in tasks if t["operation"] == "match_clues"
              and reference["clue_source_id"] in t["source_scope"]]
    if len(target) != 1 or any(t["macro_id"] == REFERENCE_MACRO for t in tasks):
        raise ValueError("reference_acquisition_owner_not_unique")
    target = target[0]
    target["depends_on"].append(REFERENCE_MACRO)
    field = reference["match_field"]
    target["input_contract"][REFERENCE_MACRO] = {field: "str"}
    description = "Read the " + field.replace("_", " ") + " in the supplied reference resource"
    root = {"macro_id": REFERENCE_MACRO, "role": "discovery",
            "operation": "observe_reference", "depends_on": [],
            "input_contract": {}, "output_schema": {field: "str"},
            "source_scope": [REFERENCE_SOURCE],
            "solver_template": "observe_reference",
            "relation_need": description,
            "evidence_plan": {"description": description,
                              "source_observation_targets": {REFERENCE_SOURCE: 1}}}
    return [root, *tasks]
