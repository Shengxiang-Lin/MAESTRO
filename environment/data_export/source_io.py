"""Shared *environment* source reader and generation-manifest checks.

No DA-SFT/DA-GRPO data preparation code is imported here.
"""
from __future__ import annotations

import json
from pathlib import Path

from environment.persistence import file_digest as digest, read_jsonl
from environment.evidence_semantics.policy import CANONICAL_EPISODE_FORMAT, SEMANTICS_VERSION

ROOT = Path(__file__).resolve().parents[2]


def verify_renderer_hash(expected_sha256: str | None,
                                 renderer: Path, source: str) -> None:
    if not expected_sha256:
        raise ValueError(f"{source}_o1_prompt_renderer_hash_missing")
    if expected_sha256 == digest(renderer):
        return
    raise ValueError(f"{source}_o1_prompt_renderer_drift")


def settings_for(turns_path: Path, scenes_path: Path, stage: str) -> dict:
    path = Path(turns_path).parent / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if stage == "trusted":
        if (manifest.get("episode_format") != CANONICAL_EPISODE_FORMAT
                or manifest.get("evidence_semantics_version") != SEMANTICS_VERSION):
            raise ValueError("trusted_generation_contract_mismatch")
        expected = manifest.get("scenes_sha256")
        cfg = manifest
        code_hash = (manifest.get("code_sha256") or {}).get("prompt_renderer.py")
    elif stage == "untrusted":
        if manifest.get("decision_semantics_version") != SEMANTICS_VERSION:
            raise ValueError("untrusted_generation_contract_mismatch")
        recorded = manifest.get("input_sha256") or []
        expected = recorded[0] if recorded else None
        cfg = manifest.get("settings") or {}
        code_hash = (manifest.get("source_code_sha256") or {}).get(
            "../trajectory_synthesis/main/prompt_renderer.py"
        )
    else:
        raise ValueError("unknown_generation_stage")
    if not expected or digest(scenes_path) != expected:
        raise ValueError(f"{stage}_scene_manifest_hash_mismatch")
    verify_renderer_hash(
        code_hash,
        ROOT / "environment/trajectory_synthesis/main/prompt_renderer.py",
        stage,
    )
    max_attempts = cfg.get("max_attempts", cfg.get("max_rounds"))
    if type(max_attempts) is not int or max_attempts < 1:
        raise ValueError(f"{stage}_invalid_max_attempts")
    sub_model, model_alias = cfg.get("sub_model"), cfg.get("model_alias")
    if not isinstance(sub_model, str) or not sub_model:
        raise ValueError(f"{stage}_invalid_sub_model")
    if not isinstance(model_alias, str) or not model_alias:
        raise ValueError(f"{stage}_invalid_model_alias")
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


def read_reward_snapshots(path, *, source, progress=False):
    """Index a single bank's raw journal IDs; qualification happens after replay."""
    from environment.evidence_intervention.rewards.decision_reward_state import is_private_reward_snapshot

    if source not in {"benign", "untrusted"}:
        raise ValueError("invalid_reward_snapshot_source")
    states = {}
    for row in read_jsonl(path, progress=progress, desc="Read reward snapshots"):
        cid, rnd = row["round_sample_id"], row["decision_round"]
        if not isinstance(cid, str) or not cid or type(rnd) is not int or rnd < 1:
            raise ValueError("invalid_" + source + "_reward_snapshot_identity")
        key = (cid, rnd)
        if key in states:
            raise ValueError("duplicate_" + source + "_reward_snapshot")
        state = row.get("state")
        if not is_private_reward_snapshot(state, rnd):
            raise ValueError("invalid_" + source + "_reward_snapshot_contract")
        states[key] = state
    return states
