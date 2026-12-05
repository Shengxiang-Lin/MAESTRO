"""Construct, validate and replay compact published Cases.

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

from .source_io import index_rows, read_jsonl, digest, settings_for, read_reward_snapshots
from . import identity

CASE_SCHEMA = "maestro.orchestration_case"
CASE_LAYOUT = "published_source_conditioned_clean_reference_links"

def index_clean_cases(cases):
    result = {}
    for case in cases:
        if case.get("source") != "canonical":
            continue
        cid = case["case_id"]
        if cid in result:
            raise ValueError("case_reference:duplicate_clean_case:" + cid)
        result[cid] = case
    return result


def resolve_clean_episode(case, clean_cases):
    """Resolve the trusted episode owned by a clean Case or referenced by a fault Case."""
    if "clean_case_id" not in case:
        if case.get("source") != "canonical":
            raise ValueError("case_reference:missing_clean_link")
        episode = case.get("clean")
        if not isinstance(episode, dict):
            raise ValueError("case_reference:missing_inline_episode")
        return episode
    cid = case["clean_case_id"]
    if (case.get("source") not in identity.INTERVENTION_SOURCES or "clean" in case
            or cid != identity.canonical_case_id(case["scene_id"])):
        raise ValueError("case_reference:invalid_clean_link")
    owner = clean_cases.get(cid)
    if owner is None:
        raise ValueError("case_reference:missing_clean_case:" + cid)
    episode = owner.get("clean")
    reference = case.get("clean_reference_id")
    if (owner.get("case_id") != cid or owner.get("source") != "canonical"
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
        if (case.get("source") not in identity.DECISION_SOURCES
                or {"kind", "benign", "untrusted"} & case.keys()
                or "globally_recovered" in (case.get("recovery") or {})
                or {"fork_round", "publication_status"} & (case.get("intervention") or {}).keys()):
            raise ValueError("case_reference:invalid_source_contract")
        linked = "clean_case_id" in case
        if case.get("source") == "canonical":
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
        if case.get("source") in identity.INTERVENTION_SOURCES:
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
        "schema": CASE_SCHEMA, "case_id": identity.canonical_case_id(scene["task_id"]),
        "scene_id": scene["task_id"],
        "question": scene["question"],
        "clean_reference_id": episode["clean_reference_id"],
        "source": "canonical",
        "clean": deepcopy(episode),
        "fault": {"atoms": [], "applied_events": []},
        "recovery": {
            "publication_status": "accepted",
            "execution_outcome": "clean_completed",
            "observable_issues": [],
            "main_decisions": [],
            "invalidations": [],
            "revalidations": [],
        },
    }


def intervention_case(
    scene: dict, clean: dict, entry: dict, journal: dict, *,
    published: bool, source: str,
):
    if source not in identity.INTERVENTION_SOURCES:
        raise ValueError("case_reference:invalid_intervention_source")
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
        "source": source,
        "clean_case_id": identity.canonical_case_id(scene["task_id"]),
        "intervention": {
            "episode": deepcopy(ep),
            "decision_round": entry["main_decision_round"],
            "scenario_blueprint": entry.get("scenario_blueprint"),
            "observable_scenario": observable_scenario,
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
            # Publication validates only the reviewed next decision.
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
                  *, source: str, progress: bool = False):
    """Keep published Cases only; count discarded candidates without copying them."""
    if source not in identity.INTERVENTION_SOURCES:
        raise ValueError("case_reference:invalid_intervention_source")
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
        if case_id not in published:
            status_counts["diagnostic" if isinstance(data.get("episode"), dict) else "no_episode"] += 1
            update_counts(number)
            continue
        case = intervention_case(
            scenes[scene_id], clean[scene_id], item, data,
            published=True, source=source,
        )
        if case is None:
            raise ValueError("published_case_missing_episode:" + case_id)
        expected = {k: v for k, v in case["intervention"]["episode"].items() if k != "outcome"}
        expected["round_sample_id"] = case_id
        if expected != published[case_id]:
            raise ValueError("published_episode_journal_drift:" + case_id)
        cases.append(case)
        status_counts["accepted"] += 1
        update_counts(number)
    if set(published) != {c["case_id"] for c in cases}:
        raise ValueError("unmatched_untrusted_published_episodes")
    return cases, status_counts


def verify_partition(directory, scenes, clean, cases, states, partition,
                     accepted_scenes_path, episodes_path, reports_path):
    from environment.evidence_intervention.decision_reward_replay import replay_reward_states
    from environment.evidence_intervention.inspection.decision_impact import decision_impact
    from environment.evidence_intervention.scenario.single_turn_selection import current_public_witness
    from environment.evidence_intervention.scenario.observable_scenarios import classify_observable_scenario
    root = Path(directory)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("input_sha256") != [digest(p) for p in
            (accepted_scenes_path, reports_path, episodes_path)]
            or manifest["settings"].get("impact_partition") != partition):
        raise ValueError("intervention_source_or_partition_mismatch")
    cfg = manifest["settings"]
    if any(c["source"] != partition or c["recovery"]["decision_accepted"] is not True for c in cases):
        raise ValueError("unpublished_or_wrong_partition_case")
    published = {c["case_id"]: c for c in cases}
    seen = set()
    for number, row in enumerate(read_jsonl(root / "round_index.jsonl")):
        cid = row["round_sample_id"]
        if cid not in published:
            continue
        case = published[cid]
        sid, rnd = case["scene_id"], row["main_decision_round"]
        if case.get("source") != partition or case["intervention"]["decision_round"] != rnd:
            raise ValueError("intervention_case_source_or_round_mismatch:" + cid)
        data = json.loads((root / "journal" / f"{number:06d}.json").read_text(encoding="utf-8"))
        audit, episode = data["private_audit"], data["episode"]
        if cid in seen or len(data["turns"]) != 1 or data["status"] != "single_turn_accepted":
            raise ValueError("intervention_invalid_final_journal")
        seen.add(cid)
        witness = {"fault_events_applied": audit.get("fault_events_applied", [])}
        replayed = replay_reward_states(scenes[sid], episode, audit,
            max_parallel_tasks=cfg["max_parallel_tasks"], max_retries=cfg["max_retries"],
            model_alias=cfg["model_alias"], witness_audit=witness)
        if replayed != audit.get("decision_reward_states") or replayed != [states[(cid, rnd)]]:
            raise ValueError("intervention_reward_replay_drift:" + cid)
        rebuilt = {**audit, **witness, "decision_reward_states": replayed}
        impact = decision_impact(clean[sid], episode, rebuilt)
        if impact != partition or audit.get("goal_partition") != partition:
            raise ValueError("intervention_goal_partition_drift:" + cid)
        issues, conflicts = current_public_witness(rebuilt, rnd)
        realized = classify_observable_scenario(issues, conflicts)
        if realized != case["intervention"]["observable_scenario"]:
            raise ValueError("intervention_observable_scenario_drift:" + cid)
    if seen != set(published):
        raise ValueError("intervention_missing_final_journal")


def collect_goal_preserving(root, *, scenes, clean, accepted_scenes_path,
                            episodes_path, reports_path, progress=False):
    from environment.supervision.decisions import _build_decisions
    cases, status_counts = collect_intervention_cases(root, scenes, clean, source="goal_preserving", progress=progress)
    accepted = {c["case_id"] for c in cases}
    states = read_reward_snapshots(root / "private/decision_reward_states.jsonl",
                                  partition="goal_preserving", progress=progress)
    verify_partition(root, scenes, clean, cases, states, "goal_preserving",
                     accepted_scenes_path, episodes_path, reports_path)
    settings = settings_for(root / "main_turns.jsonl", accepted_scenes_path, "goal_preserving")
    decisions, labels = _build_decisions(
        [("goal_preserving", read_jsonl(root / "main_turns.jsonl"), settings)],
        scenes, accepted, states, progress=progress)
    if (len(decisions) != len(cases) or
            set(states) != {(d["case_id"], d["decision_round"]) for d in decisions}):
        raise ValueError("benign_partition_coverage")
    claims = read_jsonl(root / "private/claim_state_supervision.jsonl")
    return (*qualify_preserving_export(cases, decisions, labels, claims), status_counts)


def qualify_preserving_export(cases, decisions, labels, claims):
    """Translate only unified foreign keys, after raw-bank replay succeeds.

    Keep decision_id, prompt, action, reward payload and the original episode
    untouched so stage Thinking and signed journals remain independently
    verifiable. Claim snapshots must follow the same case mapping.
    """
    def qualify(raw):
        return identity.unified_intervention_case_id("goal_preserving", raw)
    return (
        [{**c, "case_id": qualify(c["case_id"])} for c in cases],
        [{**d, "case_id": qualify(d["case_id"])} for d in decisions],
        [{**l, "case_id": qualify(l["case_id"])} for l in labels],
        [{**c, "round_sample_id": qualify(c["round_sample_id"])} for c in claims],
    )
