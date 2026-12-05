"""Shared root-relative configuration for both goal-impact intervention partitions."""
from __future__ import annotations

import json
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "environment" / "configs" / "goal_disrupting.yaml"
PRESERVING_CONFIG = DEFAULT_CONFIG.with_name("goal_preserving.yaml")

_REQUIRED = {
    "input": {"canonical_dir"},
    "generation": {
        "output_dir", "max_scenes", "branches_per_scene",
        "round_sampling_strategy", "seed",
        "max_rounds", "max_cost", "max_retries", "max_parallel_tasks",
        "workers", "mode", "report_max_revisions", "main_max_revisions",
        "sub_model", "model_alias",
        "perturbation_operations", "max_candidates_per_round",
        "max_distractors_per_fault", "max_selected_per_round",
        "target_main_turns", "diagnostics", "impact_partition", "capacity_only",
    },
    "model": {
        "author_api_base", "author_model", "critic_api_base",
        "critic_model", "temperature", "author_max_tokens",
        "critic_max_tokens", "api_key_env", "author_enable_thinking", "critic_enable_thinking", "timeout",
    },
    "subagent_model": {
        "author_api_base", "author_model", "critic_api_base",
        "critic_model", "temperature", "author_max_tokens",
        "critic_max_tokens", "api_key_env", "author_enable_thinking", "critic_enable_thinking", "timeout",
    },
}


def _path(value: str | Path) -> Path:
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError("untrusted_path_must_be_nonempty")
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def _canonical_paths(root: Path) -> dict:
    return {
        "scenes_path": root / "main/accepted_scenes.jsonl",
        "reports_path": root / "subagent/subtasks.jsonl",
        "canonical_episodes_path": root / "main/episodes.jsonl",
    }


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict:
    config_file = Path(path).expanduser().resolve()
    if not config_file.is_file():
        raise FileNotFoundError("untrusted_config_not_found:" + str(config_file))
    data = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) != set(_REQUIRED):
        raise ValueError("untrusted_config_invalid_sections")
    for section, allowed in _REQUIRED.items():
        actual = data[section]
        if not isinstance(actual, dict):
            raise ValueError("untrusted_config_section_not_mapping:" + section)
        if set(actual) - allowed:
            raise ValueError("untrusted_unknown_config_key:" + section)
    source, run, model = data["input"], data["generation"], data["model"]
    report_model = data["subagent_model"]
    root = _path(source.get("canonical_dir"))
    config = {
        "canonical_dir": root,
        **_canonical_paths(root),
        "output_dir": _path(run.get("output_dir")),
        "max_scenes": run.get("max_scenes"),
        "branches_per_scene": run.get("branches_per_scene"),
        "round_sampling_strategy": run.get(
            "round_sampling_strategy", "chronological"
        ),
        "seed": run.get("seed", 17),
        "max_candidates_per_round": run.get(
            "max_candidates_per_round", None
        ),
        "max_distractors_per_fault": run.get(
            "max_distractors_per_fault", None
        ),
        "max_selected_per_round": run.get(
            "max_selected_per_round", None
        ),
        "target_main_turns": run.get("target_main_turns"),
        "diagnostics": run.get("diagnostics", False),
        "capacity_only": run.get("capacity_only", False),
        "impact_partition": run.get("impact_partition", "all"),
        "perturbation_operations": run.get("perturbation_operations", [
            "omission", "substitution", "misbinding", "misderivation", "distortion",
        ]),
        "max_rounds": run.get("max_rounds", 16),
        "max_cost": run.get("max_cost", 80),
        "max_retries": run.get("max_retries", 1),
        "max_parallel_tasks": run.get("max_parallel_tasks", 4),
        "workers": run.get("workers", 16),
        "mode": run.get("mode", "template"),
        "report_max_revisions": run.get("report_max_revisions", 2),
        "main_max_revisions": run.get("main_max_revisions", 2),
        "sub_model": run.get("sub_model", "qwen3-8b"),
        "model_alias": run.get("model_alias", "model_1"),
        "author_api_base": model.get("author_api_base"),
        "author_model": model.get("author_model"),
        "critic_api_base": model.get("critic_api_base"),
        "critic_model": model.get("critic_model"),
        "temperature": model.get("temperature", 0.3),
        "author_enable_thinking": model.get("author_enable_thinking"),
        "critic_enable_thinking": model.get("critic_enable_thinking"),
        "timeout": model.get("timeout", 180),
        "author_max_tokens": model.get("author_max_tokens", 2800),
        "critic_max_tokens": model.get("critic_max_tokens", 1200),
        "api_key_env": model.get("api_key_env", "OPENAI_API_KEY"),
        "report_author_api_base": report_model.get("author_api_base"),
        "report_author_model": report_model.get("author_model"),
        "report_critic_api_base": report_model.get("critic_api_base"),
        "report_critic_model": report_model.get("critic_model"),
        "report_temperature": report_model.get("temperature", 0.3),
        "report_author_enable_thinking": report_model.get("author_enable_thinking"),
        "report_critic_enable_thinking": report_model.get("critic_enable_thinking"),
        "report_timeout": report_model.get("timeout", 180),
        "report_author_max_tokens": report_model.get("author_max_tokens", 2800),
        "report_critic_max_tokens": report_model.get("critic_max_tokens", 1200),
        "report_api_key_env": report_model.get("api_key_env", "OPENAI_API_KEY"),
    }
    _validate_config(config)
    return config


def _validate_config(config: dict) -> None:
    from environment.authoring.clients import validate_generation_options
    for prefix in ("", "report_"):
        validate_generation_options(config, prefix=prefix)
        timeout = config[prefix + "timeout"]
        if type(timeout) is not int or timeout < 1:
            raise ValueError("invalid_" + prefix + "timeout")
    # None means every accepted Main feedback round in every Question.
    # An omitted limit selects all accepted feedback rounds.
    if config["branches_per_scene"] is not None and (
        type(config["branches_per_scene"]) is not int
        or config["branches_per_scene"] < 1
    ):
        raise ValueError("untrusted_invalid_branches_per_scene")
    if config["round_sampling_strategy"] not in {
        "chronological", "stratified", "evidence_aware",
    }:
        raise ValueError("untrusted_invalid_round_sampling_strategy")
    for key in ("max_rounds", "max_cost",
                "max_parallel_tasks", "workers", "author_max_tokens",
                "critic_max_tokens", "report_author_max_tokens",
                "report_critic_max_tokens"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError("untrusted_invalid_" + key)
    for key in (
        "seed", "max_retries",
        "report_max_revisions", "main_max_revisions",
    ):
        if type(config[key]) is not int or config[key] < 0:
            raise ValueError("untrusted_invalid_" + key)
    if config["max_scenes"] is not None and (
        type(config["max_scenes"]) is not int or config["max_scenes"] < 1
    ):
        raise ValueError("untrusted_invalid_max_scenes")
    if config["mode"] not in {"llm", "template"}:
        raise ValueError("untrusted_mode_requires_template_or_llm")
    # The maintained CLI accepts only the current single-turn, scenario-first
    # path. Invalid obsolete configuration keys fail the strict schema check.
    from .perturbation import variants_for
    for field, minimum, maximum in (
        ("max_candidates_per_round", 1, 128),
        ("max_distractors_per_fault", 1, 10),
        ("max_selected_per_round", 1, 8),
    ):
        value = config[field]
        if value is not None and (
            type(value) is not int or not minimum <= value <= maximum
        ):
            raise ValueError("untrusted_invalid_" + field)
    if config["target_main_turns"] is not None and (
        type(config["target_main_turns"]) is not int
        or config["target_main_turns"] < 1
    ):
        raise ValueError("untrusted_invalid_target_main_turns")
    if type(config["diagnostics"]) is not bool:
        raise ValueError("untrusted_invalid_diagnostics")
    variants_for(config["perturbation_operations"])
    from .inspection.decision_impact import PARTITIONS
    if config["impact_partition"] not in PARTITIONS:
        raise ValueError("invalid_impact_partition")
    if config["workers"] > 64 or config["max_rounds"] > 64:
        raise ValueError("untrusted_worker_or_round_limit")
    for key in ("sub_model", "model_alias"):
        if not isinstance(config[key], str) or not config[key].strip():
            raise ValueError("untrusted_missing_" + key)
    if type(config["capacity_only"]) is not bool:
        raise ValueError("invalid_capacity_only")
    main_mode = report_mode = "template" if config["capacity_only"] else config["mode"]
    for mode, keys in (
        (main_mode, ("author_api_base", "author_model")),
        (report_mode, ("report_author_api_base", "report_author_model")),
    ):
        if mode == "llm":
            for key in keys:
                if not isinstance(config[key], str) or not config[key].strip():
                    raise ValueError("untrusted_missing_" + key)


def generate_from_config(
    path: str | Path = DEFAULT_CONFIG, *, expected_partition: str | None = None,
    **overrides,
) -> dict:
    cfg = load_config(path)
    # Input files are always derived together from one reviewed Canonical bank.
    allowed = {"canonical_dir", "output_dir", "max_scenes", "branches_per_scene",
               "workers", "mode", "target_main_turns", "diagnostics", "capacity_only"}
    for key, value in overrides.items():
        if key not in allowed:
            raise ValueError("unknown_intervention_override:" + key)
        if value is not None:
            cfg[key] = value
    if expected_partition is not None and cfg["impact_partition"] != expected_partition:
        raise ValueError("intervention_config_partition_mismatch")
    root = _path(cfg.pop("canonical_dir"))
    output = _path(cfg["output_dir"])
    if (output.resolve() == root.resolve() or root.resolve() in output.resolve().parents
            or output.resolve() in root.resolve().parents):
        raise ValueError("intervention_output_overlaps_canonical")
    canonical = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    if canonical.get("status") not in {"done", "partial"}:
        raise ValueError("intervention_requires_accepted_canonical")
    # A frozen prefix and its counterfactual must share one visible budget
    # and specialist identity. Older banks can still be reproduced using
    # their original explicit configuration, but cannot silently mix.
    manifest = json.loads((root / "main/manifest.json").read_text(encoding="utf-8"))
    for old, new in (("max_attempts", "max_rounds"), ("sub_model", "sub_model"),
                     ("model_alias", "model_alias")):
        if manifest.get(old) != cfg[new]:
            raise ValueError("canonical_intervention_policy_contract_mismatch:" + new)
    cfg.update(_canonical_paths(root))
    cfg["output_dir"] = output
    _validate_config(cfg)

    from environment.input_validation import require_input_files
    require_input_files("untrusted", trusted_scenes=cfg["scenes_path"],
                        trusted_reports=cfg["reports_path"],
                        trusted_episodes=cfg["canonical_episodes_path"])

    from environment.authoring.clients import review_clients
    from .generate_interventions import generate_interventions

    main_mode = report_mode = "template" if cfg["capacity_only"] else cfg["mode"]
    author = critic = report_author = report_critic = None

    if main_mode == "llm":
        author, critic = review_clients(
            api_base=cfg["author_api_base"],
            author_model=cfg["author_model"],
            critic_api_base=cfg["critic_api_base"],
            critic_model=cfg["critic_model"],
            api_key_env=cfg["api_key_env"],
            temperature=cfg["temperature"],
            author_max_tokens=cfg["author_max_tokens"],
            critic_max_tokens=cfg["critic_max_tokens"],
            author_enable_thinking=cfg["author_enable_thinking"],
            critic_enable_thinking=cfg["critic_enable_thinking"],
            timeout=cfg["timeout"],
        )
    if report_mode == "llm":
        report_author, report_critic = review_clients(
            api_base=cfg["report_author_api_base"],
            author_model=cfg["report_author_model"],
            critic_api_base=cfg["report_critic_api_base"],
            critic_model=cfg["report_critic_model"],
            api_key_env=cfg["report_api_key_env"],
            temperature=cfg["report_temperature"],
            author_max_tokens=cfg["report_author_max_tokens"],
            critic_max_tokens=cfg["report_critic_max_tokens"],
            author_enable_thinking=cfg["report_author_enable_thinking"],
            critic_enable_thinking=cfg["report_critic_enable_thinking"],
            timeout=cfg["report_timeout"],
        )

    # Pass only executable generation parameters to the runner. Model
    # endpoint secrets and local Author/Critic clients never enter public
    # main_turns.jsonl or private fault-alignment metadata.
    for key in (
        "mode",
        "author_api_base", "critic_api_base", "temperature",
        "author_max_tokens", "critic_max_tokens", "api_key_env", "author_enable_thinking", "critic_enable_thinking", "timeout",
        "report_author_api_base", "report_critic_api_base",
        "report_temperature", "report_author_max_tokens",
        "report_critic_max_tokens", "report_api_key_env",
        "author_enable_thinking", "critic_enable_thinking", "timeout",
        "report_author_enable_thinking", "report_critic_enable_thinking", "report_timeout",
    ):
        cfg.pop(key)
    result = generate_interventions(
        **cfg, overwrite=False, no_progress=False,
        author=author, critic=critic,
        report_author=report_author, report_critic=report_critic,
        main_mode=main_mode, report_mode=report_mode,
    )
    if result.get("main_training_turns", 0):
        from .orchestration.thinking import publish_thinking
        from .storage import _atomic_json
        result["thinking"] = publish_thinking(cfg["scenes_path"], cfg["output_dir"],
            partition=cfg["impact_partition"])
        _atomic_json(cfg["output_dir"] / "summary.json", result)
    return result
