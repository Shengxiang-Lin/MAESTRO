"""Frozen, evaluator-only Scene/claim context for unified MAESTRO datasets.

These private sidecars are NOT policy prompts or baseline labels.
The canonical exporter freezes them with the base data; downstream GRPO
never consults mutable generation directories.
"""
from __future__ import annotations

from itertools import chain
import json
from pathlib import Path

from .source_io import digest, read_jsonl

SCENE_FILE = "private/scenes.jsonl"
CLAIM_FILE = "private/claim_state_supervision.jsonl"
PRIVATE_FILES = (SCENE_FILE, CLAIM_FILE)
CONTEXT_SCHEMA = "maestro.private_evaluator_context.v1"
CLAIM_SCHEMA = "claim_source_dependency"


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temp.replace(path)


def _claim_requirements(decisions):
    """Derive the same case/round contract for publication and verification."""
    required = set()
    scene_for_case = {}
    for row in decisions:
        case, scene, rnd = row["case_id"], row["scene_id"], row["decision_round"]
        if type(rnd) is not int or rnd < 1:
            raise ValueError("private_context_invalid_decision_round")
        if scene_for_case.setdefault(case, scene) != scene:
            raise ValueError("private_context_case_scene_conflict")
        if rnd > 1:
            required.add((case, rnd))
    return required, scene_for_case


def _validated_claims(records, required, scene_for_case, *, frozen):
    """Filter raw inputs or strictly verify frozen snapshots with one contract.

    Raw generation banks can contain unused cases. A frozen bank must contain
    only published pre-action snapshots. Preserve diagnostic error categories
    while applying identical identity, schema and chronology checks.
    """
    claims = []
    seen = set()
    for record in records:
        case = record.get("round_sample_id")
        rnd = record.get("main_can_act_from_round")
        if not isinstance(case, str) or type(rnd) is not int or rnd < 2:
            raise ValueError("unified_private_claim_identity_mismatch" if frozen
                             else "private_context_invalid_claim_snapshot")
        if record.get("schema") != CLAIM_SCHEMA or record.get("private_only") is not True:
            raise ValueError("unified_private_claim_schema_mismatch" if frozen
                             else "private_context_invalid_claim_snapshot")
        key = (case, rnd)
        if key not in required:
            if frozen:
                raise ValueError("unified_private_claim_identity_mismatch")
            continue
        if key in seen:
            raise ValueError("unified_private_claim_identity_mismatch" if frozen
                             else "private_context_duplicate_claim_snapshot")
        if record.get("task_id") != scene_for_case[case]:
            raise ValueError("unified_private_claim_identity_mismatch" if frozen
                             else "private_context_claim_scene_mismatch")
        for node in record.get("claim_nodes", []):
            observed = node.get("observed_in_round")
            if type(observed) is not int or not 1 <= observed < rnd:
                raise ValueError("unified_private_claim_future_information" if frozen
                                 else "private_context_future_claim")
        seen.add(key)
        claims.append(record)
    return claims, seen


def collect_private_context(
    scenes: dict[str, dict], decisions: list[dict], claim_path: Path,
    *, trusted_claims=(),
) -> tuple[list[dict], list[dict], dict]:
    """Keep only selected Scenes and exact Trusted/Untrusted pre-action claims."""
    selected_scene_ids = {row["scene_id"] for row in decisions}
    if not selected_scene_ids <= scenes.keys():
        raise ValueError("private_context_unknown_scene")
    scene_rows = [scenes[sid] for sid in sorted(selected_scene_ids)]
    for scene in scene_rows:
        if not isinstance(scene.get("macro_graph"), dict) or not isinstance(
            scene.get("world"), dict
        ):
            raise ValueError("private_context_scene_missing_graph_or_world")

    required, scene_for_case = _claim_requirements(decisions)
    source_present = claim_path.is_file()
    records = chain(trusted_claims, read_jsonl(claim_path) if source_present else ())
    claims, found = _validated_claims(records, required, scene_for_case, frozen=False)
    claims.sort(key=lambda x: (x["round_sample_id"], x["main_can_act_from_round"]))
    return scene_rows, claims, {
        "scene_count": len(scene_rows),
        "required_claim_snapshots": len(required),
        "present_claim_snapshots": len(found),
        "missing_claim_snapshots": len(required - found),
        "claim_source_present": source_present,
    }


def publish_private_context(
    output_dir: Path, *, scenes: dict[str, dict], decisions: list[dict],
    claim_path: Path, manifest: dict, trusted_claims=(),
) -> dict:
    """Write private evaluator inputs and bind them to the base manifest."""
    root = Path(output_dir)
    scene_rows, claim_rows, counts = collect_private_context(
        scenes, decisions, Path(claim_path), trusted_claims=trusted_claims
    )
    if counts["missing_claim_snapshots"]:
        raise ValueError("private_context_missing_required_claims:"
                         + str(counts["missing_claim_snapshots"]))
    _write_jsonl(root / SCENE_FILE, scene_rows)
    _write_jsonl(root / CLAIM_FILE, claim_rows)
    hashes = {name: digest(root / name) for name in PRIVATE_FILES}
    manifest["private_context"] = {
        "schema": CONTEXT_SCHEMA,
        "file_sha256": hashes,
        "claim_source_sha256": (
            digest(claim_path) if claim_path.is_file() else None
        ),
        **counts,
    }
    return manifest["private_context"]


def verify_private_context(
    source_dir: Path, *, decisions: list[dict] | None = None,
    require_complete: bool = True,
) -> dict:
    """Validate immutable evaluator sidecars; never look at raw Environment."""
    root = Path(source_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    meta = manifest.get("private_context")
    if (not isinstance(meta, dict) or meta.get("schema") != CONTEXT_SCHEMA
            or set(meta.get("file_sha256", {})) != set(PRIVATE_FILES)):
        raise ValueError(
            "unified_missing_private_context: re-export the canonical dataset "
            "from matching generation inputs."
        )
    for name, expected in meta["file_sha256"].items():
        path = root / name
        if not path.is_file() or digest(path) != expected:
            raise ValueError("unified_private_context_checksum_changed:" + name)
    scenes = read_jsonl(root / SCENE_FILE)
    if (len(scenes) != len({r.get("task_id") for r in scenes})
            or any(not isinstance(row.get("macro_graph"), dict)
                   or not isinstance(row.get("world"), dict) for row in scenes)):
        raise ValueError("unified_private_scene_integrity")
    if len(scenes) != meta.get("scene_count"):
        raise ValueError("unified_private_scene_count_mismatch")
    claims = read_jsonl(root / CLAIM_FILE)
    if len(claims) != meta.get("present_claim_snapshots"):
        raise ValueError("unified_private_claim_count_mismatch")
    if decisions is None:
        decisions = read_jsonl(root / "decisions.jsonl")
    scene_ids = {row["scene_id"] for row in decisions}
    if scene_ids != {row["task_id"] for row in scenes}:
        raise ValueError("unified_private_scene_decision_mismatch")
    expected_claims, scene_for_case = _claim_requirements(decisions)
    _, seen = _validated_claims(claims, expected_claims, scene_for_case, frozen=True)
    if meta.get("required_claim_snapshots") != len(expected_claims):
        raise ValueError("unified_private_claim_required_count_mismatch")
    if meta.get("missing_claim_snapshots") != len(expected_claims - seen):
        raise ValueError("unified_private_claim_missing_count_mismatch")
    if require_complete and expected_claims - seen:
        raise ValueError(
            f"unified_global_judge_missing_claim_snapshots:{len(expected_claims-seen)}. "
            "Re-export from matching Untrusted claim snapshots; "
            "never substitute future or different-run evidence."
        )
    return meta
