"""Read-only input selection and fresh Main-only Pilot replay."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from environment.authoring.clients import review_clients
from environment.generate_question.stages import read_jsonl
from environment.trusted.config import DEFAULT_CONFIG, load_config
from .generate_turns import generate_turns, _digest, _write_jsonl


def select(scenes, accepted, failures, controls):
    if controls < 0:
        raise ValueError("negative_control_count")
    by_id = {s["task_id"]: s for s in scenes}
    good = {s["task_id"]: s for s in accepted}
    bad = {s["task_id"] for s in failures}
    if (len(by_id) != len(scenes) or len(good) != len(accepted)
            or len(bad) != len(failures) or set(good) & bad
            or not (set(good) | bad) <= set(by_id)
            or any(by_id[k] != s for k, s in good.items())):
        raise ValueError("retry_original_scene_bank_mismatch")
    control_ids = sorted(good, key=lambda k: hashlib.sha256(k.encode()).hexdigest())[:controls]
    selected = [s for s in scenes if s["task_id"] in bad or s["task_id"] in control_ids]
    return selected, sorted(bad), control_ids


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--controls", type=int, default=10)
    args = p.parse_args(argv)
    root, out = args.batch_dir.resolve(), args.output_dir.resolve()
    old = root / "trusted/main"
    scenes = root / "question/questions/scenes.jsonl"
    reports = root / "trusted/subagent/subtasks.jsonl"
    if out == root or any(out == x or x in out.parents for x in (
            root / "question", root / "trusted", root / "untrusted", root / "unified")):
        raise ValueError("retry_output_overlaps_existing_data")
    manifest = json.loads((old / "manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("scenes_sha256") != _digest(scenes)
            or manifest.get("reports_sha256") != _digest(reports)
            or manifest.get("mode") != "llm_reviewed"
            or manifest.get("freeze_dispatch") is not True):
        raise ValueError("retry_original_manifest_mismatch")
    chosen, bad, controls = select(read_jsonl(scenes),
        read_jsonl(old / "accepted_scenes.jsonl"), read_jsonl(old / "failed.jsonl"), args.controls)
    if not chosen:
        raise ValueError("retry_no_selected_scenes")
    cfg = load_config(args.config)
    for key in ("max_attempts", "sub_model", "model_alias", "author_model", "critic_model"):
        if cfg[key] != manifest[key]:
            raise ValueError("retry_config_differs_from_original:" + key)
    if cfg["main_max_revisions"] != manifest["max_revisions"]:
        raise ValueError("retry_revision_budget_changed")
    out.mkdir(parents=True, exist_ok=True)
    selected = out / "selected_scenes.jsonl"
    selection = {"failed_ids": bad, "control_ids": controls,
                 "original_manifest_sha256": _digest(old / "manifest.json")}
    selection_path = out / "selection.json"
    if selection_path.exists():
        if json.loads(selection_path.read_text(encoding="utf-8")) != selection or read_jsonl(selected) != chosen:
            raise ValueError("retry_selection_changed")
    else:
        if any(out.iterdir()):
            raise ValueError("retry_output_not_empty")
        _write_jsonl(selected, chosen)
        selection_path.write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    author, critic = review_clients(
        api_base=cfg["api_base"], author_model=cfg["author_model"],
        critic_model=cfg["critic_model"], api_key_env=cfg["api_key_env"],
        temperature=cfg["main_temperature"], timeout=cfg["timeout"],
        author_max_tokens=cfg["main_author_max_tokens"],
        critic_max_tokens=cfg["main_critic_max_tokens"])
    summary = generate_turns(
        scenes_path=selected, reports_path=reports, output_dir=out / "main",
        author=author, critic=critic, max_revisions=cfg["main_max_revisions"],
        max_attempts=cfg["max_attempts"], sub_model=cfg["sub_model"],
        model_alias=cfg["model_alias"], author_model=cfg["author_model"],
        critic_model=cfg["critic_model"], workers=cfg["main_workers"],
        freeze_dispatch=True)
    passed = {s["task_id"] for s in read_jsonl(out / "main/accepted_scenes.jsonl")}
    report = {"previous_failures": len(bad), "recovered_failures": len(passed & set(bad)),
              "previously_accepted_controls": len(controls),
              "accepted_controls": len(passed & set(controls)),
              "still_failed_ids": sorted(set(bad) - passed),
              "regressed_control_ids": sorted(set(controls) - passed),
              "summary": summary}
    (out / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
