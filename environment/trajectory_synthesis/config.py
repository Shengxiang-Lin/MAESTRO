"""Strict single-YAML configuration for the complete trusted stage."""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "environment" / "configs" / "trajectory_synthesis.yaml"

_SECTIONS = {
    "input": {"scenes"},
    "generation": {
        "output_dir", "max_scenes", "evidence_limit", "max_attempts",
        "sub_model", "model_alias", "diagnostics",
    },
    "model": {"api_base", "author", "critic", "api_key_env", "timeout"},
    "subagent": {
        "workers", "max_revisions", "temperature",
        "author_max_tokens", "critic_max_tokens", "author_enable_thinking", "critic_enable_thinking", "flush_every",
    },
    "main": {
        "workers", "max_revisions", "temperature",
        "author_max_tokens", "critic_max_tokens", "author_enable_thinking", "critic_enable_thinking",
    },
}


def _path(value: str | Path) -> Path:
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError("trusted_config_path_must_be_nonempty")
    candidate = Path(value).expanduser()
    return candidate if candidate.is_absolute() else ROOT / candidate


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError("trusted_config_not_found:" + str(source))
    try:
        data = yaml.safe_load(source.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError("trusted_invalid_yaml") from exc
    if not isinstance(data, dict) or set(data) != set(_SECTIONS):
        raise ValueError("trusted_config_sections_invalid")
    for group, allowed in _SECTIONS.items():
        section = data[group]
        if not isinstance(section, dict) or set(section) - allowed:
            raise ValueError("trusted_config_unknown_or_invalid_section:" + group)

    source_cfg = data["input"]
    generate = data["generation"]
    model = data["model"]
    sub = data["subagent"]
    main = data["main"]
    result = {
        "scenes_path": _path(source_cfg.get("scenes")),
        "output_dir": _path(generate.get("output_dir")),
        "max_scenes": generate.get("max_scenes"),
        "diagnostics": generate.get("diagnostics", False),
        "evidence_limit": generate.get("evidence_limit", 12),
        "max_attempts": generate.get("max_attempts", 16),
        "sub_model": generate.get("sub_model"),
        "model_alias": generate.get("model_alias"),
        "api_base": model.get("api_base"),
        "author_model": model.get("author"),
        "critic_model": model.get("critic") or model.get("author"),
        "api_key_env": model.get("api_key_env"),
        "timeout": model.get("timeout", 180),
        "subagent_workers": sub.get("workers", 16),
        "subagent_max_revisions": sub.get("max_revisions", 2),
        "subagent_temperature": sub.get("temperature", 0.55),
        "subagent_author_enable_thinking": sub.get("author_enable_thinking"),
        "subagent_critic_enable_thinking": sub.get("critic_enable_thinking"),
        "subagent_author_max_tokens": sub.get("author_max_tokens", 1100),
        "subagent_critic_max_tokens": sub.get("critic_max_tokens", 800),
        "flush_every": sub.get("flush_every", 1),
        "main_workers": main.get("workers", 16),
        "main_max_revisions": main.get("max_revisions", 2),
        "main_temperature": main.get("temperature", 0.1),
        "main_author_enable_thinking": main.get("author_enable_thinking"),
        "main_critic_enable_thinking": main.get("critic_enable_thinking"),
        "main_author_max_tokens": main.get("author_max_tokens", 2800),
        "main_critic_max_tokens": main.get("critic_max_tokens", 1200),
    }
    from environment.authoring.clients import validate_generation_options
    for prefix in ("subagent_", "main_"):
        validate_generation_options(result, prefix=prefix)
    if type(result["diagnostics"]) is not bool:
        raise ValueError("trusted_invalid_diagnostics")
    for name in (
        "api_base", "author_model", "critic_model", "sub_model", "model_alias",
    ):
        if not isinstance(result[name], str) or not result[name].strip():
            raise ValueError("trusted_config_required:" + name)
    if result["api_key_env"] is not None and (
        not isinstance(result["api_key_env"], str)
        or not result["api_key_env"].strip()
    ):
        raise ValueError("trusted_config_invalid_api_key_env")
    for name in (
        "evidence_limit", "max_attempts", "timeout", "subagent_workers",
        "subagent_max_revisions", "subagent_author_max_tokens",
        "subagent_critic_max_tokens", "main_workers", "main_max_revisions",
        "main_author_max_tokens", "main_critic_max_tokens", "flush_every",
    ):
        value = result[name]
        minimum = 0 if name in (
            "evidence_limit", "subagent_max_revisions",
            "main_max_revisions",
        ) else 2 if name == "max_attempts" else 1
        if type(value) is not int or value < minimum:
            raise ValueError("trusted_config_invalid_" + name)
    if any(result[name] > 64 for name in ("subagent_workers", "main_workers")):
        raise ValueError("trusted_config_worker_limit")
    if any(result[name] > 8 for name in (
        "subagent_max_revisions", "main_max_revisions",
    )):
        raise ValueError("trusted_config_revision_limit")
    if (result["max_scenes"] is not None and (
        type(result["max_scenes"]) is not int or result["max_scenes"] < 1
    )):
        raise ValueError("trusted_config_invalid_max_scenes")
    for name in ("subagent_temperature", "main_temperature"):
        value = result[name]
        if type(value) not in (int, float) or not 0 <= value <= 2:
            raise ValueError("trusted_config_invalid_" + name)
    return result
