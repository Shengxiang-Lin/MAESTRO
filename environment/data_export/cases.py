"""Canonical clean references for compact paired Case storage.

Only clean Cases own the complete trusted episode. Fault Cases reference it
by case ID and clean-reference identity. Resolve locally for offline consumers;
never add the resolved episode to a Main policy prompt.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from tqdm.auto import tqdm

from .source_io import index_rows, read_jsonl

CASE_SCHEMA = "maestro.orchestration_case"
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


def clean_case(scene: dict, episode: dict):
    return {
        "schema": CASE_SCHEMA, "case_id": "clean:" + scene["task_id"],
        "scene_id": scene["task_id"],
        "question": scene["question"],
        "clean_reference_id": episode["clean_reference_id"],
        "kind": "clean",
        "clean": deepcopy(episode),
        "untrusted": None,
        "fault": {"atoms": [], "applied_events": []},
        "recovery": {
            "publication_status": "accepted",
            "execution_outcome": "clean_completed",
            "globally_recovered": None,
            "observable_issues": [],
            "main_decisions": [],
            "invalidations": [],
            "revalidations": [],
        },
    }


def intervention_case(
    scene: dict, clean: dict, entry: dict, journal: dict, *,
    published: bool,
):
    scenario_id = entry["round_sample_id"]
    audit = journal.get("private_audit") or {}
    ep = journal.get("episode")
    if not isinstance(ep, dict):
        return None
    if (journal.get("task_id") != scene["task_id"]
            or journal.get("round_sample_id") != scenario_id
            or ep.get("task_id") != scene["task_id"]
            or ep.get("branch_round") != entry["main_decision_round"]):
        raise ValueError("untrusted_journal_identity_mismatch:" + scenario_id)
    if ep.get("clean_reference_id") != clean["clean_reference_id"]:
        raise ValueError("untrusted_clean_reference_mismatch:" + scenario_id)
    recorded = (audit.get("clean_reference_identity") or {}).get(
        "clean_reference_id"
    )
    if recorded is not None and recorded != clean["clean_reference_id"]:
        raise ValueError("untrusted_private_clean_identity_mismatch")
    if published and journal.get("status") != "single_turn_accepted":
        raise ValueError("untrusted_published_case_not_accepted")
    if published and audit.get("parallel_batches_verified") is not True:
        raise ValueError("untrusted_published_case_not_dependency_safe")
    from environment.evidence_intervention.scenario.single_turn_selection import current_public_witness
    from environment.evidence_intervention.scenario.observable_scenarios import classify_observable_scenario
    issues, conflicts = current_public_witness(audit, entry["main_decision_round"])
    observable_scenario = classify_observable_scenario(issues, conflicts)
    invalidations = (audit.get("runtime") or {}).get("invalidations") or []
    return {
        "schema": CASE_SCHEMA,
        "case_id": scenario_id,
        "scene_id": scene["task_id"],
        "question": scene["question"],
        "clean_reference_id": clean["clean_reference_id"],
        "kind": "fault_injected",
        "clean_case_id": "clean:" + scene["task_id"],
        "untrusted": {
            "episode": deepcopy(ep),
            "fork_round": entry["main_decision_round"],
            "scenario_blueprint": entry.get("scenario_blueprint"),
            "observable_scenario": observable_scenario,
            "publication_status": journal.get("status"),
        },
        # All of this belongs in the private paired Case, not in prompts.
        "fault": {
            "atoms": deepcopy(
                (audit.get("event_scenario") or {}).get("fault_atoms")
                or audit.get("faults") or []
            ),
            "applied_events": deepcopy(audit.get("fault_events_applied") or []),
            "injection_details": deepcopy(audit.get("faults") or []),
        },
        "recovery": {
            "publication_status": journal.get("status"),
            "execution_outcome": audit.get("execution_outcome"),
            "decision_accepted": published,
            # Single-turn publication validates the next decision only; it
            # never executes the pending Sub-Agent batch or proves recovery.
            "globally_recovered": None,
            "observable_issues": deepcopy(
                audit.get("observable_issue_snapshots") or []
            ),
            "main_decisions": [{
                "round": row.get("round"),
                "decision_kind": row.get("decision_kind"),
                "task_ids": row.get("task_ids", []),
                "mode": row.get("mode"),
            } for row in audit.get("decision_audit") or []],
            "invalidations": deepcopy(invalidations),
            "revalidations": deepcopy(
                (audit.get("runtime") or {}).get("revalidations") or []
            ),
        },
    }


def collect_intervention_cases(bank_dir: Path, scenes: dict, clean: dict,
                  *, progress: bool = False):
    """Read reviewed and diagnostic cases from either intervention partition."""
    index_path = bank_dir / "round_index.jsonl"
    if not index_path.is_file():
        raise FileNotFoundError("untrusted_round_index_missing:" + str(index_path))
    published = index_rows(
        read_jsonl(bank_dir / "episodes.jsonl", progress=progress,
                   desc="Read Intervention episodes"),
        "round_sample_id", "untrusted_published_episode",
    )
    cases, seen = [], set()
    status_counts = Counter()
    entries = read_jsonl(index_path, progress=progress, desc="Read Intervention candidate index")
    bar = tqdm(enumerate(entries), total=len(entries), desc="Intervention Cases",
               unit="case", disable=not progress, mininterval=0.5)
    def update_counts(number: int) -> None:
        if progress and ((number + 1) % 128 == 0 or number + 1 == len(entries)):
            bar.set_postfix(
                accepted=status_counts["accepted"],
                diagnostic=status_counts["diagnostic"],
                skipped=(status_counts["screened_out"] +
                         status_counts["missing_final_journal"] +
                         status_counts["no_episode"]),
                refresh=number + 1 == len(entries),
            )

    for number, item in bar:
        case_id = item["round_sample_id"]
        if case_id in seen:
            raise ValueError("duplicate_untrusted_round_index_case")
        seen.add(case_id)
        journal_path = bank_dir / "journal" / f"{number:06d}.json"
        if not journal_path.is_file():
            status_counts["missing_final_journal"] += 1
            update_counts(number)
            continue
        data = json.loads(journal_path.read_text(encoding="utf-8"))
        if data.get("status") == "not_selected_for_language_review":
            # Simulation may enumerate thousands of legitimate alternatives,
            # but these were not reviewed as trainable complete Episodes.
            status_counts["screened_out"] += 1
            update_counts(number)
            continue
        scene_id = item["question_id"]
        if scene_id not in scenes or scene_id not in clean:
            raise ValueError("untrusted_scene_without_clean_pair:" + scene_id)
        case = intervention_case(
            scenes[scene_id], clean[scene_id], item, data,
            published=case_id in published,
        )
        if case is not None:
            cases.append(case)
            status_counts["accepted" if case_id in published
                          else "diagnostic"] += 1
        else:
            status_counts["no_episode"] += 1
        update_counts(number)
    if not set(published) <= {
        c["case_id"] for c in cases if c["recovery"]["decision_accepted"]
    }:
        raise ValueError("unmatched_untrusted_published_episodes")
    return cases, status_counts
