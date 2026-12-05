"""Stage-owned Thinking publication and strict unified join."""
from __future__ import annotations

from collections import Counter
import json
import re
from pathlib import Path

from tqdm.auto import tqdm

from environment.persistence import (
    file_digest as digest, read_jsonl, write_json_atomic, write_jsonl_atomic,
)
from .thinking.context import SCHEMA, _hash_json, _index
from .thinking.constructor import construct

FILE = "thinking.jsonl"
MANIFEST = "thinking_manifest.json"
VIEW = "views/thinking.jsonl"
CONSTRUCTOR_FILES = (
    "thinking/constructor.py", "thinking/context.py", "thinking/relations.py",
    "thinking/witnesses.py", "thinking/progress.py",
    "../evidence_semantics/support.py", "../evidence_semantics/alternatives.py",
    "../evidence_semantics/support_trace.py", "../evidence_semantics/policy.py",
    "../evidence_semantics/public_records.py",
    "../evidence_semantics/claim_comparison.py", "../evidence_semantics/report_surface.py",
    "../evidence_intervention/inspection/public_goal.py",
    "../evidence_intervention/rewards/decision_reward_state.py",

)


def constructor_source_hashes():
    """Identify every local constructor source, not only its entry point."""
    root = Path(__file__).parent
    return {name: digest(root / name) for name in CONSTRUCTOR_FILES}


def _valid_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _validate_constructor_sources(hashes):
    if (not isinstance(hashes, dict) or set(hashes) != set(CONSTRUCTOR_FILES)
            or not all(_valid_digest(value) for value in hashes.values())):
        raise ValueError("thinking_constructor_source_manifest_invalid")
    return hashes


def intervention_constructor_hash():
    return digest(Path(__file__).parent / "thinking/intervention.py")


def publish_stage(root, decisions, labels, snapshots, scenes, *, source, progress=True):
    """Publish status/text only; do not duplicate prompts or private state."""
    from environment.data_export.decision_supervision import build
    from environment.data_export.identity import DECISION_SOURCES

    if source not in DECISION_SOURCES:
        raise ValueError("thinking_unknown_source")
    root = Path(root)
    scene_index = _index(scenes, lambda x: x["task_id"])
    label_index = _index(labels, lambda x: x["decision_id"])
    snapshot_index = _index(snapshots, lambda x: (x["round_sample_id"], x["main_can_act_from_round"]))
    if any(d["source"] != source for d in decisions):
        raise ValueError("thinking_wrong_stage_source")
    if set(label_index) != {d["decision_id"] for d in decisions}:
        raise ValueError("thinking_label_coverage")
    rows, _ = build(decisions, labels, scenes) if decisions else ([], {})
    output = []
    reasons, states, coverage = Counter(), Counter(), Counter()
    with tqdm(rows, desc=f"[{dict(canonical='Canonical', goal_preserving='Goal-preserving', goal_disrupting='Goal-disrupting').get(source, source)}] Reasoning supervision", unit="decision", disable=not progress) as bar:
        for row in bar:
            label = label_index[row["decision_id"]]
            snapshot = snapshot_index.get((row["case_id"], row["decision_round"]))
            item = construct(row, label, snapshot, scene=scene_index[row["scene_id"]])
            states[item["status"]] += 1
            if item["status"] == "constructed":
                for key, value in item.pop("diagnostics").items():
                    if isinstance(value, (int, bool)):
                        coverage[key] += value
            else:
                reasons[item["reason"]] += 1
                item.pop("unobserved_identifiers", None)
            output.append(item)
            bar.set_postfix(constructed=states["constructed"], requires_review=states["requires_review"], refresh=False)
    verify_rows(output, decisions)
    write_jsonl_atomic(root / FILE, output)
    source_hashes = constructor_source_hashes()
    report = {"schema": SCHEMA, "source": source, "decisions": len(output),
              "constructed": states["constructed"], "requires_review": states["requires_review"],
              "review_reasons": dict(sorted(reasons.items())),
              "coverage": dict(sorted(coverage.items())),
              "file_sha256": digest(root / FILE),
              "constructor_sha256": source_hashes["thinking/constructor.py"],
              "constructor_source_sha256": source_hashes}
    if source != "canonical":
        report["intervention_constructor_sha256"] = intervention_constructor_hash()
    write_json_atomic(root / MANIFEST, report, compact=True, trailing_newline=True)
    return report


def verify_rows(rows, decisions):
    by_id = _index(decisions, lambda x: x["decision_id"])
    by_row = _index(rows, lambda x: x["decision_id"])
    if set(by_id) != set(by_row):
        raise ValueError("thinking_decision_coverage_mismatch")
    for did, row in by_row.items():
        decision = by_id[did]
        if (row.get("schema") != SCHEMA or row.get("source") != decision["source"]
                or row.get("scene_id") != decision["scene_id"]
                or row.get("input_sha256") != _hash_json([decision["prompt"], decision["reference_action"]])):
            raise ValueError("thinking_decision_identity_mismatch:" + did)
        if "action_reasoning_target" in row:
            if (row.get("status") != "constructed" or decision["reference_action"]["action"] != "complete"
                    or row["action_reasoning_target"] not in {
                        "The received operands support all requested outputs; further retrieval is unnecessary.",
                        "The received evidence supports completion without resolving the remaining nonblocking discrepancies."
                    }):
                raise ValueError("thinking_invalid_action_projection:" + did)
        if row.get("status") == "constructed":
            if not isinstance(row.get("thinking"), str) or not row["thinking"].strip() or "reason" in row:
                raise ValueError("thinking_invalid_target:" + did)
        elif row.get("status") != "requires_review" or "thinking" in row or not row.get("reason"):
            raise ValueError("thinking_invalid_status:" + did)


def publish_unified(root, stage_dirs, decisions, manifest):
    """Aggregate stage records; never generate Thinking in the exporter."""
    stage_dirs = tuple(stage_dirs)
    if len(stage_dirs) != 3 or not all(
        (Path(d) / FILE).is_file() and (Path(d) / MANIFEST).is_file()
        for d in stage_dirs
    ):
        raise ValueError("thinking_incomplete_stage_publication")
    rows, source_manifests = [], {}
    intervention_hashes = {}
    current_sources = constructor_source_hashes()
    for source, directory in zip(("canonical", "goal_disrupting", "goal_preserving"), stage_dirs):
        directory = Path(directory)
        meta = json.loads((directory / MANIFEST).read_text(encoding="utf-8"))
        stage_rows = read_jsonl(directory / FILE)
        if (meta.get("schema") != SCHEMA or meta.get("source") != source
                or meta.get("file_sha256") != digest(directory / FILE)
                or meta.get("decisions") != len(stage_rows)):
            raise ValueError("thinking_stage_manifest_mismatch:" + source)
        hashes = _validate_constructor_sources(meta.get("constructor_source_sha256"))
        if (meta.get("constructor_sha256") != hashes["thinking/constructor.py"]
                or hashes != current_sources):
            raise ValueError("thinking_constructor_source_drift:" + source)
        extension = meta.get("intervention_constructor_sha256")
        if extension is not None:
            if source == "canonical" or extension != intervention_constructor_hash():
                raise ValueError("thinking_intervention_constructor_source_drift:" + source)
            intervention_hashes[source] = extension
        statuses = Counter(row.get("status") for row in stage_rows)
        if any(type(meta.get(key)) is not int or meta[key] != statuses[key]
               for key in ("constructed", "requires_review")):
            raise ValueError("thinking_stage_status_count_mismatch:" + source)
        verify_rows(stage_rows, [d for d in decisions if d["source"] == source])
        rows.extend(stage_rows)
        source_manifests[source] = digest(directory / MANIFEST)
    verify_rows(rows, decisions)
    root = Path(root)
    write_jsonl_atomic(root / VIEW, rows)
    manifest["thinking_supervision"] = {
        "schema": SCHEMA, "file": VIEW, "sha256": digest(root / VIEW),
        "source_manifests": source_manifests,
        "constructor_source_sha256": current_sources,
        "status_counts": dict(Counter(x["status"] for x in rows)),
        **({"intervention_constructor_sha256_by_source": intervention_hashes}
           if intervention_hashes else {}),
    }


def verify_stage_sources(manifest, stage_dirs):
    """Original-bank audit only; frozen training never needs stage directories."""
    stage_dirs = tuple(stage_dirs)
    if len(stage_dirs) != 3:
        raise ValueError("thinking_incomplete_stage_publication")
    expected = manifest["thinking_supervision"]["source_manifests"]
    for source, directory in zip(("canonical", "goal_disrupting", "goal_preserving"), stage_dirs):
        directory = Path(directory)
        path = directory / MANIFEST
        if digest(path) != expected[source]:
            raise ValueError("thinking_stage_source_manifest_drift:" + source)
        meta = json.loads(path.read_text(encoding="utf-8"))
        if meta.get("source") != source or digest(directory / FILE) != meta.get("file_sha256"):
            raise ValueError("thinking_stage_source_file_drift:" + source)


def verify_unified(root, manifest, decisions, *, require_constructor=False):
    meta = manifest["thinking_supervision"]
    path = Path(root) / VIEW
    if meta.get("schema") != SCHEMA or meta.get("file") != VIEW or meta.get("sha256") != digest(path):
        raise ValueError("thinking_unified_manifest_mismatch")
    if require_constructor or "constructor_source_sha256" in meta:
        # Validate provenance under the current manifest layout. Read-only
        # integrity checks do not require equality with current source bytes.
        _validate_constructor_sources(meta.get("constructor_source_sha256"))
        sources = meta.get("source_manifests")
        if (not isinstance(sources, dict) or set(sources) != {"canonical", "goal_disrupting", "goal_preserving"}
                or not all(_valid_digest(value) for value in sources.values())):
            raise ValueError("thinking_stage_source_manifest_invalid")
    extensions = meta.get("intervention_constructor_sha256_by_source", {})
    if (not isinstance(extensions, dict) or set(extensions) - {"goal_preserving", "goal_disrupting"}
            or not all(_valid_digest(v) for v in extensions.values())):
        raise ValueError("thinking_intervention_constructor_manifest_invalid")
    rows = read_jsonl(path)
    verify_rows(rows, decisions)
    if meta.get("status_counts") != dict(Counter(x["status"] for x in rows)):
        raise ValueError("thinking_unified_count_mismatch")
