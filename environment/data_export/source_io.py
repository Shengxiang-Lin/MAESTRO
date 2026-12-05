"""Shared *environment* source reader and generation-manifest checks.

No DA-SFT/DA-GRPO data preparation code is imported here.
"""
from __future__ import annotations

import json
from pathlib import Path

from environment.persistence import file_digest as digest, read_jsonl
from environment.evidence_semantics.policy import CANONICAL_EPISODE_FORMAT, SEMANTICS_VERSION
from environment.generation_manifest import ROOT, PROMPT_RENDERER


def verify_renderer_hash(expected_sha256: str | None,
                                 renderer: Path, source: str) -> None:
    if not expected_sha256:
        raise ValueError(f"{source}_o1_prompt_renderer_hash_missing")
    if expected_sha256 == digest(renderer):
        return
    raise ValueError(f"{source}_o1_prompt_renderer_drift")


def settings_for(turns_path: Path, scenes_path: Path, phase: str) -> dict:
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
