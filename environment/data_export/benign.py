"""Replay reviewed benign interventions against immutable canonical sources."""
from collections import defaultdict, Counter
from copy import deepcopy
import json
from pathlib import Path

from environment.benign.generate import review_candidate
from environment.supervision.publication import constructor_source_hashes
from .source_io import digest, read_jsonl


def collect(path, *, accepted_scenes_path, episodes_path, turns_path, reports_path,
            scenes, clean, settings):
    artifact = json.loads(Path(path).read_text(encoding="utf-8"))
    hashes = {k: digest(p) for k, p in {
        "scenes": accepted_scenes_path, "episodes": episodes_path,
        "turns": turns_path, "reports": reports_path}.items()}
    if (artifact.get("schema") != "maestro.benign_atomic_augmentation"
            or artifact.get("private_only") is not True
            or artifact.get("input_sha256") != hashes
            or artifact.get("constructor_source_sha256") != constructor_source_hashes()):
        raise ValueError("benign_artifact_source_mismatch")
    reports, turns = defaultdict(list), defaultdict(list)
    for r in read_jsonl(reports_path):
        if r["scene_task_id"] in clean:
            reports[r["scene_task_id"]].append(r)
    for r in read_jsonl(turns_path):
        turns[r["task_id"]].append(r)
    cases, decisions, labels, claims, thinking = [], [], [], [], []
    seen = set()
    records = artifact["candidates"]
    if (artifact["summary"]["reviewed_attempts"] != len(records)
            or artifact["summary"]["accepted"] != sum(r["status"] == "reviewed" for r in records)):
        raise ValueError("benign_artifact_count_mismatch")
    for r in records:
        if r["status"] == "rejected":
            continue
        if r["status"] != "reviewed":
            raise ValueError("benign_unknown_review_status")
        sid = r["scene_id"]
        if sid not in clean or r["decision_id"] in seen:
            raise ValueError("benign_unknown_scene_or_duplicate_decision")
        result = review_candidate(scenes[sid], clean[sid], reports[sid], turns[sid],
            r["intervention"], **settings, report_critic=None, author=None,
            critic=None, recorded=r)
        if result != r or result["status"] != "reviewed":
            raise ValueError("benign_replay_rejected:" + r["decision_id"])
        seen.add(r["decision_id"])
        d = deepcopy(r["decision"])
        cases.append({"schema": "maestro.orchestration_case",
            "case_id": d["case_id"], "scene_id": sid, "question": scenes[sid]["question"],
            "kind": "benign", "clean_case_id": "clean:" + sid,
            "clean_reference_id": clean[sid]["clean_reference_id"],
            "benign": {"fork_round": d["decision_round"],
                       "intervention": deepcopy(r["intervention"]),
                       "received_prefix": deepcopy(r["received_prefix"]),
                       "decision_effect": "invariance_verified",
                       "publication_status": "reviewed"},
            "fault": {"atoms": [], "applied_events": []},
            "recovery": {"publication_status": "accepted", "decision_accepted": True}})
        decisions.append(d)
        labels.append(deepcopy(r["label"]))
        claims.append(deepcopy(r["claim_snapshot"]))
        t = deepcopy(r["thinking"])
        t.pop("diagnostics", None)
        thinking.append(t)
    return cases, decisions, labels, claims, thinking
