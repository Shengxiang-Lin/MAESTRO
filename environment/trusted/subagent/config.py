"""Internal Sub-Agent configuration view of the unified trusted.yaml.

This module does not define another YAML schema or command. Author/Critic
transport is owned by environment.authoring; report Guard remains local.
"""
from __future__ import annotations

from pathlib import Path

from environment.trusted.config import DEFAULT_CONFIG, load_config as _load


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    cfg = _load(path)
    return {
        "scenes_path": cfg["scenes_path"],
        "output_dir": cfg["output_dir"] / "subagent" / "oracle",
        "max_records": cfg["max_scenes"],
        "evidence_limit": cfg["evidence_limit"],
    }


def load_reporting_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    cfg = _load(path)
    directory = cfg["output_dir"] / "subagent"
    return {
        "source_subtasks": directory / "oracle" / "subtasks.jsonl",
        "source_scene_index": directory / "oracle" / "scene_index.jsonl",
        "output_dir": directory,
        "api_base": cfg["api_base"],
        "model": cfg["author_model"],
        "critic_api_base": None,
        "critic_model": cfg["critic_model"],
        "api_key_env": cfg["api_key_env"],
        "critic_api_key_env": None,
        "workers": cfg["subagent_workers"],
        "max_revisions": cfg["subagent_max_revisions"],
        "timeout": cfg["timeout"],
        "max_scenes": cfg["max_scenes"],
        "flush_every": cfg["flush_every"],
    }
