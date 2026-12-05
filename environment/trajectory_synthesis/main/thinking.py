"""Construct Trusted Thinking from strictly replayed accepted Main episodes."""
from pathlib import Path

from environment.persistence import read_jsonl
from environment.data_export.source_io import settings_for
from environment.data_export.canonical_reward_replay import collect_canonical_rewards
from environment.supervision.decisions import _build_decisions
from environment.supervision.publication import publish_stage
from environment.supervision.thinking.context import _index


def publish_thinking(scenes_path, reports_path, main_dir, *, progress=True):
    main_dir = Path(main_dir)
    turns_path = main_dir / "main_turns.jsonl"
    settings = settings_for(turns_path, scenes_path, "canonical")
    episodes = _index(read_jsonl(main_dir / "episodes.jsonl"), lambda x: x["task_id"])
    scenes = {x["task_id"]: x for x in read_jsonl(scenes_path) if x["task_id"] in episodes}
    turns = read_jsonl(turns_path)
    states, snapshots = collect_canonical_rewards(scenes, episodes, turns, reports_path,
                                               model_alias=settings["model_alias"])
    decisions, labels = _build_decisions([("canonical", turns, settings)], scenes, set(), states)
    return publish_stage(main_dir, decisions, labels, snapshots, list(scenes.values()),
                         source="canonical", progress=progress)
