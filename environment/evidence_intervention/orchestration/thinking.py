"""Construct Untrusted Thinking from the final reviewed fault decision."""
from pathlib import Path

from environment.persistence import read_jsonl
from environment.data_export.source_io import settings_for
from environment.supervision.decisions import _build_decisions
from environment.data_export.identity import DECISION_SOURCE_BY_PHASE
from environment.supervision.publication import publish_stage
from environment.supervision.thinking.context import _index


def publish_thinking(scenes_path, output_dir, *, partition, progress=True):
    if partition not in {"goal_preserving", "goal_disrupting"}:
        raise ValueError("invalid_intervention_thinking_partition")
    root = Path(output_dir)
    turns_path = root / "main_turns.jsonl"
    settings = settings_for(turns_path, scenes_path, partition)
    turns = read_jsonl(turns_path)
    scene_ids = {t["task_id"] for t in turns}
    scenes = {s["task_id"]: s for s in read_jsonl(scenes_path) if s["task_id"] in scene_ids}
    episodes = _index(read_jsonl(root / "episodes.jsonl"), lambda x: x["round_sample_id"])
    state_rows = read_jsonl(root / "private/decision_reward_states.jsonl")
    states = {key: row["state"] for key, row in _index(
        state_rows, lambda x: (x["round_sample_id"], x["decision_round"])).items()}
    snapshots = read_jsonl(root / "private/claim_state_supervision.jsonl")
    decisions, labels = _build_decisions([(partition, turns, settings)], scenes, set(episodes), states)
    return publish_stage(root, decisions, labels, snapshots, list(scenes.values()),
                         source=DECISION_SOURCE_BY_PHASE[partition], progress=progress)
