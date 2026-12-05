"""Single owner of serialized dataset and training join identities.

Bank-local slots are used only to replay a bank or resolve its Scene.
Qualified case IDs must survive every cross-bank reward/evidence join.
"""
from __future__ import annotations

DECISION_SOURCES = ("canonical", "goal_preserving", "goal_disrupting")
INTERVENTION_SOURCES = DECISION_SOURCES[1:]

PRESERVING_CASE_PREFIX = "goal_preserving:"
CANONICAL_PREFIX = "canonical:"


def decision_id_prefix(phase: str) -> str:
    """Serialized decision identity uses the production phase, not trust."""
    if phase not in DECISION_SOURCES:
        raise ValueError("invalid_decision_identity_phase")
    return phase + ":"


def raw_intervention_case_id(case_id: str) -> str:
    """Recover the bank-local slot for Scene/decision identity checks only.

    Never use this projection as a reward or evidence join key.
    """
    if not isinstance(case_id, str) or not case_id:
        raise ValueError("invalid_intervention_round_identity")
    return case_id.removeprefix(PRESERVING_CASE_PREFIX)


def unified_intervention_case_id(partition: str, round_sample_id: str) -> str:
    """Qualify a bank-local candidate slot at the unified merge boundary.

    Preserve bank-local disrupting case slots and the original decision ID
    when exporting a bank. The two
    banks may assign the same slot to different fault variants; the raw slot
    remains the identifier for journal replay, never a cross-bank identity.
    """
    if not isinstance(round_sample_id, str) or not round_sample_id:
        raise ValueError("invalid_intervention_round_identity")
    if partition == "goal_preserving":
        return PRESERVING_CASE_PREFIX + round_sample_id
    if partition == "goal_disrupting":
        return round_sample_id
    raise ValueError("invalid_intervention_identity_partition")


def canonical_case_id(scene_id: str) -> str:
    return CANONICAL_PREFIX + scene_id


def canonical_sample_id(scene_id: str, round_number: int) -> str:
    return f"{scene_id}-round-{round_number:02d}"


def canonical_decision_id(scene_id: str, round_number: int) -> str:
    return decision_id_prefix("canonical") + canonical_sample_id(scene_id, round_number)


def intervention_decision_id(partition: str, raw_case_id: str, round_number: int) -> str:
    if partition not in INTERVENTION_SOURCES:
        raise ValueError("invalid_intervention_identity_partition")
    return f"{decision_id_prefix(partition)}{raw_case_id}:round:{round_number:02d}"


def intervention_sample_id(case_id: str, round_number: int) -> str:
    """Keep the qualified case ID, not the bank-local slot."""
    return f"{case_id}-decision-round-{round_number:02d}"


def pair_group_id(scene_id: str, round_number: int) -> str:
    return f"{scene_id}:decision-round:{round_number:02d}"


def case_belongs_to_scene(case_id: str, scene_id: str) -> bool:
    if not isinstance(case_id, str) or not isinstance(scene_id, str):
        return False
    if case_id.startswith(CANONICAL_PREFIX):
        return case_id == canonical_case_id(scene_id)
    return raw_intervention_case_id(case_id).startswith(scene_id + "-")


def split_training_sample_id(sample_id: str) -> tuple[str, int]:
    if not isinstance(sample_id, str):
        raise ValueError("Invalid global-context sample_id")
    if sample_id.startswith(CANONICAL_PREFIX):
        scene, separator, digit = sample_id[len(CANONICAL_PREFIX):].rpartition("-round-")
        if not scene or not separator:
            raise ValueError("Invalid canonical global-context sample_id")
        branch = canonical_case_id(scene)
    elif "-decision-round-" in sample_id:
        branch, digit = sample_id.rsplit("-decision-round-", 1)
    else:
        raise ValueError("Invalid global-context sample_id")
    if not digit.isdigit() or int(digit) < 1:
        raise ValueError("Invalid global-context decision round")
    return branch, int(digit)


def training_data_source(source: str) -> str:
    """Return the explicit method-facing source label for a decision."""
    if source not in DECISION_SOURCES:
        raise ValueError("invalid_training_data_source")
    return "maestro_" + source


INTERVENTION_DATA_SOURCES = tuple(training_data_source(source) for source in INTERVENTION_SOURCES)
