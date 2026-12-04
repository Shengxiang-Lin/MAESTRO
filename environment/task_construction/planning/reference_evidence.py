"""Initial reference acquisition with no pre-acquisition clue disclosure."""
from __future__ import annotations

import copy

from environment.schema import digest

REFERENCE_SOURCE = "reference_media"
REFERENCE_MACRO = "M0"
POLICY = "deferred_reference_observation"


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
            "modality": source["modality"]}


def source_role(reference):
    return {"source_id": REFERENCE_SOURCE, "modality": reference["modality"],
            "title": "Supplied reference " + reference["modality"],
            "purpose": "Extract the identifying cue from the supplied reference resource",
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
    target["input_contract"][REFERENCE_MACRO] = {"cue": "str"}
    description = "Read the identifying cue in the supplied reference resource"
    root = {"macro_id": REFERENCE_MACRO, "role": "discovery",
            "operation": "observe_reference", "depends_on": [],
            "input_contract": {}, "output_schema": {"cue": "str"},
            "source_scope": [REFERENCE_SOURCE],
            "solver_template": "observe_reference",
            "relation_need": description,
            "evidence_plan": {"description": description,
                              "source_observation_targets": {REFERENCE_SOURCE: 1}}}
    return [root, *tasks]
