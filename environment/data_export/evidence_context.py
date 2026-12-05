"""Freeze compact, private evidence products for published decision pairs.

WorkProducts are candidates for grounding, not Main-visible observations.
Published together with the canonical unified export.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

from .source_io import digest, read_jsonl
from .private_context import _write_jsonl
from .identity import unified_intervention_case_id, DECISION_SOURCE_BY_PHASE
from environment.trajectory_synthesis.main.trajectory_builder import clean_reference_identity
from environment.trajectory_synthesis.subagent.report.surface import reviewed_public_view

TRUSTED = "private/trusted_evidence.jsonl"
UNTRUSTED = "private/untrusted_evidence.jsonl"
FILES = (TRUSTED, UNTRUSTED)
SCHEMA = "maestro.private_evidence_products.v1"


def collect(scenes, cases, decisions, reports_path, goal_disrupting_dir, *, goal_preserving_dir=None):
    """Only accepted Scenes and fault branches; join by explicit IDs."""
    goal_disrupting_dir = Path(goal_disrupting_dir)
    manifest = json.loads((goal_disrupting_dir/"manifest.json").read_text(encoding="utf-8"))
    hashes = manifest.get("input_sha256", [])
    if len(hashes)<2 or digest(reports_path)!=hashes[1]:
        raise ValueError("evidence_trusted_source_hash_mismatch")
    selected = {d["scene_id"] for d in decisions}
    clean = {c["scene_id"]: c for c in cases if c["kind"] == "clean"}
    branches = {c["case_id"]: c for c in cases if c["kind"] == "fault_injected" or
                (c["kind"] == "benign" and (c.get("fault") or {}).get("atoms"))}
    reports = defaultdict(dict)
    # Stream large reviewed records instead of retaining every execution trace.
    with Path(reports_path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            sid, tid = row["scene_task_id"], row["macro_task_id"]
            if sid not in selected:
                continue
            if tid in reports[sid] or row["report_authoring"]["status"] != "accepted":
                raise ValueError("evidence_invalid_reviewed_report")
            if row["answer"] != [r["values"] for r in row["answer_with_provenance"]]:
                raise ValueError("evidence_workproduct_mismatch")
            view = reviewed_public_view(row)
            reports[sid][tid] = {
                "scene_task_id": sid, "macro_task_id": tid,
                "output_schema": row["output_schema"],
                "answer_with_provenance": row["answer_with_provenance"],
                "depends_on": row["depends_on"],
                "authorized_source_ids": row["authorized_source_ids"],
                "finish_result": row["finish_result"],
                "reviewed_finish": view["finish_result"],
                "private_only": True,
            }
    trusted = []
    for sid in sorted(selected):
        scene, by_task = scenes[sid], reports[sid]
        tasks = {t["task_id"]: t for t in scene["macro_graph"]["tasks"]}
        if set(tasks) != set(by_task):
            raise ValueError("evidence_incomplete_trusted_scene:" + sid)
        if clean_reference_identity(scene, {
                tid: {"finish_result": row["reviewed_finish"]}
                for tid,row in by_task.items()
        })["clean_reference_id"] != clean[sid]["clean_reference_id"]:
            raise ValueError("evidence_clean_reference_mismatch:" + sid)
        for tid, row in sorted(by_task.items()):
            task = tasks[tid]
            if (row["output_schema"] != task["outputs"]["typed_relation"]
                    or row["depends_on"] != task["depends_on"]
                    or row["authorized_source_ids"] != task["source_ids"]):
                raise ValueError("evidence_task_contract_mismatch:" + tid)
            trusted.append(row)
        for step in clean[sid]["clean"]["trajectory"]:
            if step["action"] != "delegate_task":
                continue
            tids = scene["macro_graph"]["reference_waves"][step["attempt"]-1]
            returned = step["result"]["subtask_results"]
            if len(tids) != len(returned):
                raise ValueError("evidence_clean_dispatch_mismatch")
            for tid, public in zip(tids, returned):
                if public.get("finish_result") != by_task[tid]["reviewed_finish"]:
                    raise ValueError("evidence_clean_public_report_mismatch:" + tid)

    needed = {d["case_id"]: d for d in decisions if d["case_id"] in branches}
    faulty = []
    seen = set()
    banks = [goal_disrupting_dir] + ([Path(goal_preserving_dir)] if goal_preserving_dir is not None else [])
    for bank in banks:
        # The two independent runs enumerate the same candidate IDs.
        # Only consume the bank corresponding to the accepted partition.
        bank_partition = "goal_disrupting" if bank == goal_disrupting_dir else "goal_preserving"
        bank_source = DECISION_SOURCE_BY_PHASE[bank_partition]
        bank_manifest = json.loads((bank / "manifest.json").read_text(encoding="utf-8"))
        if digest(reports_path) != bank_manifest["input_sha256"][1]:
            raise ValueError("evidence_trusted_source_hash_mismatch")
        for number, entry in enumerate(read_jsonl(bank / "round_index.jsonl")):
            raw_id = entry["round_sample_id"]
            cid = unified_intervention_case_id(bank_partition, raw_id)
            if cid not in needed or needed[cid]["source"] != bank_source:
                continue
            d, case = needed[cid], branches[cid]
            journal = json.loads((bank / "journal" / f"{number:06d}.json").read_text(encoding="utf-8"))
            if (cid in seen or journal["round_sample_id"] != raw_id
                    or journal["status"] != "single_turn_accepted"
                    or journal["episode"] != case["untrusted"]["episode"]):
                raise ValueError("evidence_untrusted_publication_mismatch:" + cid)
            audit = journal["private_audit"]
            events = audit["fault_events_applied"]
            if events != case["fault"]["applied_events"] or len(events) != 1:
                raise ValueError("evidence_fault_event_mismatch:" + cid)
            event = events[0]
            rnd, tid = event["actual_execution_round"], event["task_id"]
            if rnd != d["decision_round"]-1:
                raise ValueError("evidence_fault_round_mismatch")
            versions = audit["runtime"]["attempt_versions"][tid]
            if len(versions) != 1:
                raise ValueError("evidence_expected_single_attempt")
            attempt = versions[0]
            runtime = attempt["runtime"]
            faulty.append({
                "decision_id": d["decision_id"], "case_id": cid,
                "scene_id": d["scene_id"], "decision_round": d["decision_round"],
                "observed_round": rnd, "macro_task_id": tid,
                "clean_reference_id": case["clean_reference_id"],
                "attempt_version": attempt["version"],
                "status": runtime.get("status", attempt["status"]),
                "rows": attempt["rows"], "available_fields": runtime.get("available_fields", []),
                "missing_fields": runtime.get("missing_fields", []),
                "used_parent_versions": attempt["used_parent_versions"],
                "private_only": True,
            })
            seen.add(cid)
    if seen != set(needed):
        raise ValueError("evidence_missing_published_branches")
    return trusted, faulty


def publish(root, *, scenes, cases, decisions, reports_path, goal_disrupting_dir, manifest, goal_preserving_dir=None):
    trusted, faulty = collect(scenes, cases, decisions, reports_path, goal_disrupting_dir, goal_preserving_dir=goal_preserving_dir)
    for name, rows in zip(FILES, (trusted, faulty)):
        _write_jsonl(Path(root)/name, rows)
    manifest["evidence_context"] = {
        "schema": SCHEMA, "file_sha256": {n: digest(Path(root)/n) for n in FILES},
        "trusted_source_sha256": digest(reports_path),
        "trusted_reports": len(trusted), "untrusted_attempts": len(faulty),
    }
    return manifest["evidence_context"]


def verify(root, manifest=None):
    root = Path(root)
    if manifest is None:
        manifest = json.loads((root/"manifest.json").read_text(encoding="utf-8"))
    meta = manifest.get("evidence_context")
    if (not isinstance(meta, dict) or meta.get("schema") != SCHEMA
            or set(meta.get("file_sha256", {})) != set(FILES)):
        raise ValueError("unified_missing_evidence_context: re-export with matching trusted reports")
    for name, expected in meta["file_sha256"].items():
        if digest(root/name) != expected:
            raise ValueError("unified_evidence_checksum_changed:" + name)
    trusted, faulty = (read_jsonl(root/name) for name in FILES)
    if (len(trusted)!=meta["trusted_reports"] or len(faulty)!=meta["untrusted_attempts"]
            or len({(r["scene_task_id"],r["macro_task_id"]) for r in trusted})!=len(trusted)
            or len({r["decision_id"] for r in faulty})!=len(faulty)
            or not all(r.get("private_only") is True for r in trusted+faulty)):
        raise ValueError("unified_evidence_identity_or_count_mismatch")
    fault_cases = {c["case_id"] for c in read_jsonl(root/"cases.jsonl")
                   if c["kind"] == "fault_injected" or
                   (c["kind"] == "benign" and (c.get("fault") or {}).get("atoms"))}
    expected = {d["decision_id"]:(d["scene_id"],d["case_id"],d["decision_round"])
                for d in read_jsonl(root/"decisions.jsonl") if d["case_id"] in fault_cases}
    actual = {r["decision_id"]:(r["scene_id"],r["case_id"],r["decision_round"]) for r in faulty}
    if expected!=actual or any(r["observed_round"]!=r["decision_round"]-1 for r in faulty):
        raise ValueError("unified_evidence_branch_or_round_mismatch")
    return meta
