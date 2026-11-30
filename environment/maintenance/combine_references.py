"""Offline repair: validate and combine independently reviewed reference banks."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from environment.data_export.source_io import settings_for
from environment.generate_question.stages import read_jsonl
from environment.untrusted.trusted_prefix import compile_trusted_prefixes
from environment.trusted.main.generate_turns import _digest, _write_jsonl, _dump_json
from environment.trusted.main.o1_compat import o1_history, o1_prompt_from_turn
from environment.trusted.main.trajectory_builder import _hash, _history_item
from environment.decision_supervision import action_surface_issues


def index(rows, key):
    result = {row[key]: row for row in rows}
    if len(result) != len(rows):
        raise ValueError("duplicate_reference_identity:" + key)
    return result


def grouped(rows):
    result = defaultdict(list)
    for row in rows:
        result[row["task_id"]].append(row)
    return result


def validate_turns(scene, episode, turns, alignments, settings):
    """Match the native action and exact cumulative history to reviewed audit."""
    steps = episode["trajectory"]
    if len(steps) != len(turns) or len(turns) != len(alignments):
        raise ValueError("reference_round_count_mismatch")
    history = []
    waves = scene["macro_graph"]["reference_waves"]
    tasks = index(scene["macro_graph"]["tasks"], "task_id")
    for number, (step, turn, audit) in enumerate(zip(steps, turns, alignments), 1):
        action = {k: step[k] for k in ("action", "reasoning", "params")}
        if (step["attempt"] != number or turn["round"] != number
                or audit["round"] != number
                or turn["task_id"] != scene["task_id"]
                or audit["task_id"] != scene["task_id"]
                or turn["sample_id"] != scene["task_id"] + f"-round-{number:02d}"
                or turn["output"] != action
                or action_surface_issues(action)
                or turn["input"] != {"subtask_history": o1_history(history)}
                or audit["action"] != action["action"]
                or audit["action_sha256"] != _hash(action)
                or audit["prompt_sha256"] != _hash(o1_prompt_from_turn(scene, turn, **settings))
                or audit["authoring"]["status"] != "accepted"
                or audit["authoring"]["mode"] != turn["generation_mode"]):
            raise ValueError("reference_turn_or_review_mismatch")
        if action["action"] == "complete":
            if number != len(steps) or turn["generation_mode"] != "llm_reviewed_completion":
                raise ValueError("reference_completion_not_reviewed")
            continue
        if (number == len(steps)
                or turn["generation_mode"] != "llm_reviewed_contract_frozen"
                or audit["private_macro_alignment"] != waves[number - 1]):
            raise ValueError("reference_delegate_not_reviewed")
        delegated = action["params"]["tasks"]
        returned = step["result"]["subtask_results"]
        if len(delegated) != len(waves[number - 1]) or len(returned) != len(delegated):
            raise ValueError("reference_delegation_width_mismatch")
        for tid, task, report in zip(waves[number - 1], delegated, returned):
            required = tasks[tid].get("required_tools")
            if ((required is not None and task["tools"] != required)
                    or task["model"] != settings["model_alias"]
                    or report["task_instruction"] != task["task_instruction"]
                    or report["model"] != task["model"]):
                raise ValueError("reference_tool_or_report_binding_mismatch")
        history.append({
            "attempt": number, "is_parallel_batch": True,
            "subtask_results": [_history_item(row) for row in returned],
            "total_cost": 0.0, "total_steps": step["result"]["total_steps"],
        })


def load_bank(directory, scene_path, reports_path):
    manifest = json.loads((directory / "manifest.json").read_text())
    if (manifest.get("reports_sha256") != _digest(reports_path)
            or manifest.get("mode") != "llm_reviewed"
            or manifest.get("freeze_dispatch") is not True):
        raise ValueError("reference_manifest_mismatch")
    settings = settings_for(directory / "main_turns.jsonl", scene_path, "trusted")
    scenes = index(read_jsonl(directory / "accepted_scenes.jsonl"), "task_id")
    episodes = index(read_jsonl(directory / "episodes.jsonl"), "task_id")
    turns = grouped(read_jsonl(directory / "main_turns.jsonl"))
    audits = grouped(read_jsonl(directory / "private/teacher_alignment.jsonl"))
    if not (set(scenes) == set(episodes) == set(turns) == set(audits)):
        raise ValueError("reference_publication_coverage_mismatch")
    for sid, scene in scenes.items():
        validate_turns(scene, episodes[sid], turns[sid], audits[sid], settings)
    return manifest, settings, scenes, episodes, turns, audits


def combine(batch_dir, retry_dir, output_dir):
    root, retry, out = [Path(p).resolve() for p in (batch_dir, retry_dir, output_dir)]
    old = root / "trusted/main"
    scene_path = root / "question/questions/scenes.jsonl"
    reports_path = root / "trusted/subagent/subtasks.jsonl"
    if out.exists() or out in (root, retry) or any(
            p in out.parents for p in (root / "question", root / "trusted", retry)):
        raise ValueError("reference_output_must_be_fresh_and_separate")
    selection = json.loads((retry / "selection.json").read_text())
    if selection["original_manifest_sha256"] != _digest(old / "manifest.json"):
        raise ValueError("reference_retry_origin_mismatch")
    original = index(read_jsonl(scene_path), "task_id")
    left = load_bank(old, scene_path, reports_path)
    right = load_bank(retry / "main", retry / "selected_scenes.jsonl", reports_path)
    if left[1] != right[1]:
        raise ValueError("reference_prompt_settings_changed")
    for key in ("author_model", "critic_model", "max_revisions"):
        if left[0].get(key) != right[0].get(key):
            raise ValueError("reference_review_settings_changed")
    expected_retry = set(selection["failed_ids"]) | set(selection["control_ids"])
    selected = index(read_jsonl(retry / "selected_scenes.jsonl"), "task_id")
    if (set(selected) != expected_retry or set(right[2]) - expected_retry
            or any(original.get(k) != v for k, v in selected.items())):
        raise ValueError("reference_retry_selection_mismatch")
    if (set(selection["failed_ids"]) != {r["task_id"] for r in read_jsonl(old / "failed.jsonl")}
            or not set(selection["control_ids"]) <= set(left[2])):
        raise ValueError("reference_retry_control_mismatch")
    scenes, episodes, turns, audits = [], [], [], []
    origins = {}
    for sid, scene in original.items():
        bank = right if sid in right[2] else left
        if sid not in bank[2]:
            continue
        if bank[2][sid] != scene:
            raise ValueError("reference_scene_changed")
        scenes.append(scene)
        episodes.append(bank[3][sid])
        turns.extend(bank[4][sid])
        audits.extend(bank[5][sid])
        origins[sid] = "retest" if bank is right else "original"
    if not scenes:
        raise ValueError("reference_empty")
    settings = left[1]
    validated, reviews = compile_trusted_prefixes(
        scenes, read_jsonl(reports_path), max_rounds=settings["max_attempts"],
        sub_model=settings["sub_model"], model_alias=settings["model_alias"],
        clean_episodes=index(episodes, "task_id"),
    )
    if set(validated) != set(origins):
        failures = [r for r in reviews if r["status"] != "accepted"]
        raise ValueError("reference_replay_rejected:" + json.dumps(failures))
    # Keep original renderer settings and input hash for canonical exporter.
    # This is a publication bank, NOT a resumable generation checkpoint.
    manifest = {**left[0], "publication_only": True,
                "source_manifests": {"original": _digest(old / "manifest.json"),
                                     "retest": _digest(retry / "main/manifest.json")},
                "scene_origins": origins}
    summary = {"status": "done" if len(scenes) == len(original) else "partial",
               "accepted_scenes": len(scenes), "original_scene_count": len(original),
               "main_training_turns": len(turns),
               "scene_origins": dict(Counter(origins.values())),
               "actions": dict(Counter(t["output"]["action"] for t in turns)),
               "unaccepted_ids": sorted(set(original) - set(origins))}
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".combined-", dir=out.parent) as tmp:
        staging = Path(tmp) / "bank"
        staging.mkdir()
        for name, rows in (("accepted_scenes.jsonl", scenes), ("episodes.jsonl", episodes),
                           ("main_turns.jsonl", turns), ("private/teacher_alignment.jsonl", audits)):
            _write_jsonl(staging / name, rows)
        manifest["publication_sha256"] = {name: _digest(staging / name) for name in
            ("accepted_scenes.jsonl", "episodes.jsonl", "main_turns.jsonl",
             "private/teacher_alignment.jsonl")}
        _dump_json(staging / "manifest.json", manifest)
        _dump_json(staging / "summary.json", summary)
        if out.exists():
            raise ValueError("reference_output_already_exists")
        staging.rename(out)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch-dir", type=Path, required=True)
    p.add_argument("--retry-dir", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    args = p.parse_args(argv)
    print(json.dumps(combine(args.batch_dir, args.retry_dir, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
