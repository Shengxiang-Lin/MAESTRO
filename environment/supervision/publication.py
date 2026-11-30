"""Stage-owned Thinking publication and strict unified join."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from tqdm.auto import tqdm

from environment.data_export.source_io import digest, read_jsonl
from environment.untrusted.storage import _atomic_json, _atomic_jsonl
from .thinking import SCHEMA, _hash_json, _index, construct

FILE = "thinking.jsonl"
MANIFEST = "thinking_manifest.json"
VIEW = "views/thinking.jsonl"
CONSTRUCTOR_FILES = (
    "thinking.py", "thinking_context.py", "thinking_relations.py",
    "thinking_witnesses.py", "thinking_progress.py",
)


def constructor_source_hashes():
    """Identify every local constructor source, not only its entry point."""
    root = Path(__file__).parent
    return {name: digest(root / name) for name in CONSTRUCTOR_FILES}


def publish_stage(root, decisions, labels, snapshots, scenes, *, source, progress=True):
    """Publish status/text only; do not duplicate prompts or private state."""
    from environment.data_export.decision_supervision import build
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
    with tqdm(rows, desc=f"{source} Thinking", unit="decision", disable=not progress) as bar:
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
    _atomic_jsonl(root / FILE, output)
    source_hashes = constructor_source_hashes()
    report = {"schema": SCHEMA, "source": source, "decisions": len(output),
              "constructed": states["constructed"], "requires_review": states["requires_review"],
              "review_reasons": dict(sorted(reasons.items())),
              "coverage": dict(sorted(coverage.items())),
              "file_sha256": digest(root / FILE),
              "constructor_sha256": source_hashes["thinking.py"],
              "constructor_source_sha256": source_hashes}
    _atomic_json(root / MANIFEST, report)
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
        if row.get("status") == "constructed":
            if not isinstance(row.get("thinking"), str) or not row["thinking"].strip() or "reason" in row:
                raise ValueError("thinking_invalid_target:" + did)
        elif row.get("status") != "requires_review" or "thinking" in row or not row.get("reason"):
            raise ValueError("thinking_invalid_status:" + did)


def publish_unified(root, stage_dirs, decisions, manifest):
    """Aggregate stage records; never generate Thinking in the exporter."""
    present = [(Path(d) / FILE).exists() or (Path(d) / MANIFEST).exists() for d in stage_dirs]
    if not all(present):
        raise ValueError("thinking_incomplete_stage_publication")
    rows, source_manifests = [], {}
    for source, directory in zip(("clean", "untrusted"), stage_dirs):
        directory = Path(directory)
        meta = json.loads((directory / MANIFEST).read_text(encoding="utf-8"))
        stage_rows = read_jsonl(directory / FILE)
        if (meta.get("schema") != SCHEMA or meta.get("source") != source
                or meta.get("file_sha256") != digest(directory / FILE)
                or meta.get("decisions") != len(stage_rows)):
            raise ValueError("thinking_stage_manifest_mismatch:" + source)
        verify_rows(stage_rows, [d for d in decisions if d["source"] == source])
        rows.extend(stage_rows)
        source_manifests[source] = digest(directory / MANIFEST)
    verify_rows(rows, decisions)
    root = Path(root)
    _atomic_jsonl(root / VIEW, rows)
    manifest["thinking_supervision"] = {
        "schema": SCHEMA, "file": VIEW, "sha256": digest(root / VIEW),
        "source_manifests": source_manifests,
        "status_counts": dict(Counter(x["status"] for x in rows)),
    }


def verify_unified(root, manifest, decisions):
    meta = manifest["thinking_supervision"]
    path = Path(root) / VIEW
    if meta.get("schema") != SCHEMA or meta.get("file") != VIEW or meta.get("sha256") != digest(path):
        raise ValueError("thinking_unified_manifest_mismatch")
    rows = read_jsonl(path)
    verify_rows(rows, decisions)
    if meta.get("status_counts") != dict(Counter(x["status"] for x in rows)):
        raise ValueError("thinking_unified_count_mismatch")
