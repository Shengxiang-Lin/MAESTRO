"""Verify the shared simulator's disjoint goal-impact banks at export."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

from environment.supervision.decisions import _build_decisions
from environment.evidence_intervention.decision_reward_replay import replay_reward_states
from environment.evidence_intervention.inspection.decision_impact import decision_impact
from environment.evidence_intervention.scenario.single_turn_selection import current_public_witness
from environment.evidence_intervention.scenario.observable_scenarios import classify_observable_scenario
from .source_io import digest, read_jsonl, settings_for
from .cases import unified_intervention_case_id


def verify_partition(directory, scenes, clean, cases, states, partition,
                     accepted_scenes_path, episodes_path, reports_path):
    root = Path(directory)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("input_sha256") != [digest(p) for p in
            (accepted_scenes_path, reports_path, episodes_path)]
            or manifest["settings"].get("impact_partition") != partition):
        raise ValueError("intervention_source_or_partition_mismatch")
    cfg = manifest["settings"]
    published = {c["case_id"]: c for c in cases if c["recovery"]["decision_accepted"]}
    seen = set()
    for number, row in enumerate(read_jsonl(root / "round_index.jsonl")):
        cid = row["round_sample_id"]
        if cid not in published:
            continue
        case = published[cid]
        sid, rnd = case["scene_id"], row["main_decision_round"]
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
        if realized != case["untrusted"]["observable_scenario"]:
            raise ValueError("intervention_observable_scenario_drift:" + cid)
    if seen != set(published):
        raise ValueError("intervention_missing_final_journal")


def collect_goal_preserving(root, *, scenes, clean, accepted_scenes_path,
                            episodes_path, reports_path, progress=False):
    from .export import _untrusted_cases
    cases, _ = _untrusted_cases(root, scenes, clean, progress=progress)
    cases = [c for c in cases if c["recovery"]["decision_accepted"]]
    accepted = {c["case_id"] for c in cases}
    states = {}
    for item in read_jsonl(root / "private/decision_reward_states.jsonl"):
        key = (item["round_sample_id"], item["decision_round"])
        if key in states:
            raise ValueError("duplicate_benign_reward_snapshot")
        states[key] = item["state"]
    verify_partition(root, scenes, clean, cases, states, "goal_preserving",
                     accepted_scenes_path, episodes_path, reports_path)
    settings = settings_for(root / "main_turns.jsonl", accepted_scenes_path, "untrusted")
    decisions, labels = _build_decisions(
        [("benign", read_jsonl(root / "main_turns.jsonl"), settings)],
        scenes, accepted, states, progress=progress)
    if (len(decisions) != len(cases) or
            set(states) != {(d["case_id"], d["decision_round"]) for d in decisions}):
        raise ValueError("benign_partition_coverage")
    for case in cases:
        case["kind"] = "benign"
        case["benign"] = {"fork_round": case["untrusted"]["fork_round"],
                          "decision_effect": "invariance_verified",
                          "publication_status": "reviewed"}
    claims = read_jsonl(root / "private/claim_state_supervision.jsonl")
    return qualify_preserving_export(cases, decisions, labels, claims)


def qualify_preserving_export(cases, decisions, labels, claims):
    """Translate only unified foreign keys, after raw-bank replay succeeds.

    Keep decision_id, prompt, action, reward payload and the original episode
    untouched so stage Thinking and signed journals remain independently
    verifiable. Claim snapshots must follow the same case mapping.
    """
    def qualify(raw):
        return unified_intervention_case_id("benign", raw)
    return (
        [{**c, "case_id": qualify(c["case_id"])} for c in cases],
        [{**d, "case_id": qualify(d["case_id"])} for d in decisions],
        [{**l, "case_id": qualify(l["case_id"])} for l in labels],
        [{**c, "round_sample_id": qualify(c["round_sample_id"])} for c in claims],
    )
