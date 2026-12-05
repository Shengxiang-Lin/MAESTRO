"""Shared *environment* source reader and generation-manifest checks.

No DA-SFT/DA-GRPO data preparation code is imported here.
"""
from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

from environment.persistence import file_digest as digest, read_jsonl
from environment.evidence_semantics.policy import CANONICAL_EPISODE_FORMAT, SEMANTICS_VERSION
from environment.generation_manifest import ROOT, PROMPT_RENDERER, source_fingerprints

CANONICAL_SOURCE_NAMES = (
    "scenes", "canonical_accepted_scenes", "canonical_episodes", "canonical_turns",
    "canonical_reports", "canonical_manifest",
)
INTERVENTION_SOURCE_FILES = {
    "manifest": "manifest.json", "published_episodes": "episodes.jsonl",
    "main_turns": "main_turns.jsonl", "reward_states": "private/decision_reward_states.jsonl",
    "round_index": "round_index.jsonl", "claim_snapshots": "private/claim_state_supervision.jsonl",
}
SOURCE_NAMES = frozenset(CANONICAL_SOURCE_NAMES) | frozenset(
    f"{partition}_{name}" for partition in ("goal_preserving", "goal_disrupting")
    for name in INTERVENTION_SOURCE_FILES
)


def source_paths(*, scenes, accepted_scenes, episodes, turns, reports, preserving, disrupting):
    """One explicit input-file inventory for export and batch acceptance."""
    return {**dict(zip(CANONICAL_SOURCE_NAMES, map(Path, (
        scenes, accepted_scenes, episodes, turns, reports, Path(turns).parent / "manifest.json",
    )))), **{f"{partition}_{name}": Path(directory) / relative
            for partition, directory in (("goal_preserving", preserving), ("goal_disrupting", disrupting))
            for name, relative in INTERVENTION_SOURCE_FILES.items()}}


def batch_source_paths(root):
    root = Path(root)
    main = root / "canonical/main"
    return source_paths(scenes=root / "tasks/questions/scenes.jsonl",
                        accepted_scenes=main / "accepted_scenes.jsonl",
                        episodes=main / "episodes.jsonl", turns=main / "main_turns.jsonl",
                        reports=root / "canonical/subagent/subtasks.jsonl",
                        preserving=root / "goal_preserving", disrupting=root / "goal_disrupting")


def source_hashes(paths):
    if set(paths) != SOURCE_NAMES:
        raise ValueError("unified_source_file_set_mismatch")
    return {name: digest(path) for name, path in sorted(paths.items())}


def verify_source_hashes(expected, paths):
    if expected != source_hashes(paths):
        raise ValueError("unified_source_file_hash_mismatch")


JOURNAL_PARTITIONS = ("goal_preserving", "goal_disrupting")


def journal_fingerprints(paths, *, progress=False):
    """Bind final indexed journals by slot and raw bytes, including missing slots.

    Do not copy the per-journal digest map into Unified. Earlier simulation
    and review checkpoints are not read by the exporter.
    """
    from tqdm.auto import tqdm

    result = {}
    for partition in JOURNAL_PARTITIONS:
        index = paths[f"{partition}_round_index"]
        directory = index.parent / "journal"
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        count = len(read_jsonl(index))
        names = {f"{number:06d}.json" for number in range(count)}
        actual = {path.name for path in directory.glob("*.json")}
        if actual - names:
            raise ValueError("unindexed_final_journal:" + partition)
        aggregate = sha256()
        for name in tqdm(sorted(names), desc=f"Fingerprint {partition} journals",
                         unit="journal", disable=not progress, leave=False):
            value = digest(directory / name) if name in actual else "missing"
            aggregate.update(f"{name}:{value}\n".encode("ascii"))
        result[partition] = {
            "sha256": aggregate.hexdigest(), "indexed": count,
            "present": len(actual), "missing": count - len(actual),
        }
    return result


def verify_journal_fingerprints(expected, paths, *, progress=False):
    if expected != journal_fingerprints(paths, progress=progress):
        raise ValueError("unified_final_journal_fingerprint_mismatch")


def verify_renderer_hash(expected_sha256: str | None,
                                 renderer: Path, source: str) -> None:
    if not expected_sha256:
        raise ValueError(f"{source}_o1_prompt_renderer_hash_missing")
    if expected_sha256 == digest(renderer):
        return
    raise ValueError(f"{source}_o1_prompt_renderer_drift")


def settings_for(turns_path: Path, scenes_path: Path, phase: str, *, reports_path: Path | None = None) -> dict:
    """Read prompt settings from the explicitly named production bank."""
    path = Path(turns_path).parent / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if phase == "canonical":
        if (manifest.get("episode_format") != CANONICAL_EPISODE_FORMAT
                or manifest.get("evidence_semantics_version") != SEMANTICS_VERSION):
            raise ValueError("canonical_generation_contract_mismatch")
        expected = manifest.get("scenes_sha256")
        cfg = manifest
        if reports_path is not None and manifest.get("reports_sha256") != digest(reports_path):
            raise ValueError("canonical_report_manifest_hash_mismatch")
    elif phase in {"goal_preserving", "goal_disrupting"}:
        if manifest.get("decision_semantics_version") != SEMANTICS_VERSION:
            raise ValueError(f"{phase}_generation_contract_mismatch")
        recorded = manifest.get("input_sha256") or []
        expected = recorded[0] if recorded else None
        cfg = manifest.get("settings") or {}
        if cfg.get("impact_partition") != phase:
            raise ValueError(f"{phase}_generation_partition_mismatch")
    else:
        raise ValueError("unknown_generation_phase")
    if not expected or digest(scenes_path) != expected:
        raise ValueError(f"{phase}_scene_manifest_hash_mismatch")
    verify_renderer_hash(
        (manifest.get("source_code_sha256") or {}).get(PROMPT_RENDERER),
        ROOT / PROMPT_RENDERER, phase,
    )
    recorded_sources = manifest.get("source_code_sha256")
    current_sources = source_fingerprints("canonical" if phase == "canonical" else "intervention")
    if set(recorded_sources) != set(current_sources):
        raise ValueError(f"{phase}_generation_source_set_mismatch")
    drift = [name for name in current_sources if recorded_sources[name] != current_sources[name]]
    if drift:
        raise ValueError(f"{phase}_generation_source_drift:" + ",".join(drift))
    max_attempts = cfg.get("max_attempts", cfg.get("max_rounds"))
    if type(max_attempts) is not int or max_attempts < 1:
        raise ValueError(f"{phase}_invalid_max_attempts")
    sub_model, model_alias = cfg.get("sub_model"), cfg.get("model_alias")
    if not isinstance(sub_model, str) or not sub_model:
        raise ValueError(f"{phase}_invalid_sub_model")
    if not isinstance(model_alias, str) or not model_alias:
        raise ValueError(f"{phase}_invalid_model_alias")
    return {
        "max_attempts": max_attempts,
        "sub_model": sub_model,
        "model_alias": model_alias,
    }


def index_rows(items, field, description):
    result = {}
    for row in items:
        key = row.get(field)
        if not isinstance(key, str) or not key or key in result:
            raise ValueError("missing_or_duplicate_" + description)
        result[key] = row
    return result


def read_reward_snapshots(path, *, partition, progress=False):
    """Index a single bank's raw journal IDs; qualification happens after replay."""
    from environment.evidence_intervention.rewards.decision_reward_state import is_private_reward_snapshot

    if partition not in {"goal_preserving", "goal_disrupting"}:
        raise ValueError("invalid_reward_snapshot_partition")
    states = {}
    for row in read_jsonl(path, progress=progress, desc="Read reward snapshots"):
        cid, rnd = row["round_sample_id"], row["decision_round"]
        if not isinstance(cid, str) or not cid or type(rnd) is not int or rnd < 1:
            raise ValueError("invalid_" + partition + "_reward_snapshot_identity")
        key = (cid, rnd)
        if key in states:
            raise ValueError("duplicate_" + partition + "_reward_snapshot")
        state = row.get("state")
        if not is_private_reward_snapshot(state, rnd):
            raise ValueError("invalid_" + partition + "_reward_snapshot_contract")
        states[key] = state
    return states
