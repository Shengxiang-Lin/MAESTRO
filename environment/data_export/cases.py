"""Canonical clean references for compact paired Case storage.

Only clean Cases own the complete trusted episode. Fault Cases reference it
by case ID and clean-reference identity. Resolve locally for offline consumers;
never add the resolved episode to a Main policy prompt.
"""
from __future__ import annotations

CASE_LAYOUT = "clean_reference_links"
PRESERVING_CASE_PREFIX = "goal_preserving:"


def raw_intervention_case_id(case_id: str) -> str:
    """Recover the bank-local slot for Scene/decision identity checks only.

    Never use this projection as a reward or evidence join key.
    """
    if not isinstance(case_id, str) or not case_id:
        raise ValueError("invalid_intervention_round_identity")
    return case_id.removeprefix(PRESERVING_CASE_PREFIX)


def unified_intervention_case_id(source, round_sample_id):
    """Qualify a bank-local candidate slot at the unified merge boundary.

    Preserve existing disrupting IDs and stage-local decision IDs. The two
    banks may assign the same slot to different fault variants; the raw slot
    remains the identifier for journal replay, never a cross-bank identity.
    """
    if not isinstance(round_sample_id, str) or not round_sample_id:
        raise ValueError("invalid_intervention_round_identity")
    if source == "benign":
        return PRESERVING_CASE_PREFIX + round_sample_id
    if source == "untrusted":
        return round_sample_id
    raise ValueError("invalid_intervention_identity_source")


def index_clean_cases(cases):
    result = {}
    for case in cases:
        if case.get("kind") != "clean":
            continue
        cid = case["case_id"]
        if cid in result:
            raise ValueError("case_reference:duplicate_clean_case:" + cid)
        result[cid] = case
    return result


def resolve_clean_episode(case, clean_cases):
    """Resolve the trusted episode owned by a clean Case or referenced by a fault Case."""
    if "clean_case_id" not in case:
        if case.get("kind") != "clean":
            raise ValueError("case_reference:missing_clean_link")
        episode = case.get("clean")
        if not isinstance(episode, dict):
            raise ValueError("case_reference:missing_inline_episode")
        return episode
    cid = case["clean_case_id"]
    if (case.get("kind") not in {"fault_injected", "benign"} or "clean" in case
            or cid != "clean:" + case["scene_id"]):
        raise ValueError("case_reference:invalid_clean_link")
    owner = clean_cases.get(cid)
    if owner is None:
        raise ValueError("case_reference:missing_clean_case:" + cid)
    episode = owner.get("clean")
    reference = case.get("clean_reference_id")
    if (owner.get("case_id") != cid or owner.get("kind") != "clean"
            or owner.get("scene_id") != case["scene_id"]
            or owner.get("question") != case.get("question")
            or "clean_case_id" in owner
            or not isinstance(reference, str) or not reference
            or owner.get("clean_reference_id") != reference
            or not isinstance(episode, dict)
            or episode.get("clean_reference_id") != reference
            or episode.get("task_id") != case["scene_id"]
            or episode.get("question") != case.get("question")
            or not isinstance(episode.get("trajectory"), list)
            or not episode["trajectory"]):
        raise ValueError("case_reference:clean_identity_mismatch:" + cid)
    return episode


def validate_case_references(cases, *, layout=None):
    """Validate the maintained compact case layout."""
    if layout not in (None, CASE_LAYOUT):
        raise ValueError("case_reference:unknown_layout")
    clean_cases = index_clean_cases(cases)
    for case in cases:
        linked = "clean_case_id" in case
        if case.get("kind") == "clean":
            if linked:
                raise ValueError("case_reference:linked_clean_owner")
            if layout == CASE_LAYOUT:
                episode = resolve_clean_episode(case, clean_cases)
                reference = case.get("clean_reference_id")
                if (not isinstance(reference, str) or not reference
                        or episode.get("clean_reference_id") != reference
                        or episode.get("task_id") != case.get("scene_id")
                        or episode.get("question") != case.get("question")
                        or not isinstance(episode.get("trajectory"), list)
                        or not episode["trajectory"]):
                    raise ValueError("case_reference:invalid_clean_owner:" + case["case_id"])
        if case.get("kind") in {"fault_injected", "benign"}:
            if layout == CASE_LAYOUT and not linked:
                raise ValueError("case_reference:missing_clean_link")
            if linked:
                resolve_clean_episode(case, clean_cases)


def with_clean_episode(case, clean_cases):
    """Provide the resolved trusted episode to an in-memory reasoning consumer."""
    if "clean_case_id" not in case:
        return case
    episode = resolve_clean_episode(case, clean_cases)
    return {**{k: v for k, v in case.items() if k != "clean_case_id"},
            "clean": episode}
