"""Internal Main-config view of the single trusted.yaml.

No alternate Main-generation CLI or standalone Main YAML exists. The
official clean generation entrypoint is environment.trusted.generate.
"""
from __future__ import annotations

from pathlib import Path

from environment.trusted.config import DEFAULT_CONFIG, load_config as _load


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    cfg = _load(path)
    return {
        "scenes_path": cfg["scenes_path"],
        "reports_path": cfg["output_dir"] / "subagent" / "subtasks.jsonl",
        "output_dir": cfg["output_dir"] / "main",
        "max_scenes": cfg["max_scenes"],
        "workers": cfg["main_workers"],
        "mode": "llm",
        "max_revisions": cfg["main_max_revisions"],
        "max_attempts": cfg["max_attempts"],
        "sub_model": cfg["sub_model"],
        "model_alias": cfg["model_alias"],
        "author_api_base": cfg["api_base"],
        "author_model": cfg["author_model"],
        "critic_api_base": None,
        "critic_model": cfg["critic_model"],
        "api_key_env": cfg["api_key_env"],
        "temperature": cfg["main_temperature"],
        "author_max_tokens": cfg["main_author_max_tokens"],
        "critic_max_tokens": cfg["main_critic_max_tokens"],
    }
