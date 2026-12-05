"""Validated configuration for the canonical Stage 1 generator."""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "environment" / "configs" / "task_construction.yaml"

SECTIONS = {
    "input": {"max_records"},
    "generation": {
        "output_dir", "target", "seed", "macro_task_range",
        "flush_every", "knowledge_yago",
        "knowledge_max_triples", "knowledge_max_edges",
        "knowledge_min_hops", "knowledge_max_hops", "joint_candidate_probability",
        "reference_media_probability",
        "diagnostics",
    },
    "scenario": {
        "api_base", "model", "critic_api_base", "critic_model",
        "api_key_env", "critic_api_key_env", "workers",
        "max_revisions", "timeout",
        "author_enable_thinking", "critic_enable_thinking", "author_max_tokens", "critic_max_tokens",
    },
    "question": {
        "registry", "api_base", "model", "critic_api_base", "critic_model",
        "api_key_env", "critic_api_key_env", "workers",
        "max_revisions", "timeout",
        "author_enable_thinking", "critic_enable_thinking", "author_max_tokens", "critic_max_tokens",
    },
}


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    location = Path(path).expanduser().resolve()
    if not location.is_file():
        raise FileNotFoundError(f"Generator config not found: {location}")
    try:
        payload = yaml.safe_load(location.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in {location}: {exc}") from exc
    if not isinstance(payload, dict) or set(payload) != set(SECTIONS):
        raise ValueError("Config must contain exactly input, generation, "
                         "scenario and question")
    for section, allowed in SECTIONS.items():
        values = payload[section]
        if not isinstance(values, dict):
            raise ValueError("config." + section + " must be a mapping")
        unknown = set(values) - allowed
        if unknown:
            raise ValueError("Unsupported config." + section +
                             " field(s): " + repr(sorted(unknown)))
    return payload


def _path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def _resolve_question_registry(data: dict) -> tuple[dict, dict, dict]:
    """Resolve only the selected remote API models from the shared registry.

    Stage-1 config owns model selection and secret *environment variable names*.
    The central registry owns base URLs and sampling parameters. Existing
    explicit endpoints remain supported when registry is omitted.
    """
    values = dict(data)
    registry = values.get("registry")
    if not registry:
        return values, {}, {}
    path = _path(registry)
    if not path.is_file():
        raise FileNotFoundError("question_model_registry_missing:" + str(path))
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not isinstance(payload.get("models"), dict):
        raise ValueError("question_model_registry_invalid")
    models = payload["models"]

    def resolve(model_field: str, endpoint_field: str) -> dict:
        name = values.get(model_field)
        if not name:
            return {}
        entry = models.get(name)
        if not isinstance(entry, dict):
            raise ValueError("question_model_not_in_registry:" + str(name))
        if entry.get("backend") != "api" or entry.get("api_type") != "openai":
            raise ValueError("question_registry_model_not_openai_api:" + str(name))
        base = entry.get("base_url")
        if not isinstance(base, str) or not base.startswith(("https://", "http://")):
            raise ValueError("question_model_registry_missing_base_url:" + str(name))
        if not values.get(endpoint_field):
            values[endpoint_field] = base
        return entry

    author = resolve("model", "api_base")
    critic = resolve("critic_model", "critic_api_base")
    if not values.get("critic_model") and author:
        critic = author
    return values, author, critic


def _client_settings(name: str, data: dict, *, required: bool):
    from environment.authoring.clients import validate_generation_options
    validate_generation_options(data)
    if bool(data.get("api_base")) != bool(data.get("model")):
        raise ValueError(name + "_api_base_and_model_must_be_paired")
    if required and not data.get("model"):
        raise ValueError(name + "_model_required")
    for field in ("workers", "timeout"):
        if type(data.get(field)) is not int or data[field] < 1:
            raise ValueError(name + "." + field + "_must_be_positive")
    revisions = data.get("max_revisions")
    if type(revisions) is not int or not 0 <= revisions <= 8:
        raise ValueError(name + ".max_revisions_out_of_range")


def args_from_config(config: dict, *, output_dir=None,
                     target=None) -> argparse.Namespace:
    generation = config["generation"]
    scenario = config["scenario"]
    question, author_model_config, critic_model_config = (
        _resolve_question_registry(config["question"])
    )
    _client_settings("scenario", scenario, required=False)
    _client_settings("question", question, required=False)

    max_records = config["input"].get("max_records")
    chosen_target = target if target is not None else generation.get("target")
    if (type(chosen_target) is not int or chosen_target < 1 or
            type(max_records) is not int or max_records < chosen_target):
        raise ValueError("target_must_be_positive_and_at_most_max_records")
    from environment.task_construction.planning.goal_plan import (
        DEFAULT_MACRO_TASK_RANGE, validate_macro_task_range,
    )
    macro_task_range = validate_macro_task_range(
        generation.get("macro_task_range", DEFAULT_MACRO_TASK_RANGE))
    if type(generation.get("seed")) is not int:
        raise ValueError("seed_must_be_an_integer")
    flush = generation.get("flush_every", 1)
    if type(flush) is not int or flush < 1:
        raise ValueError("flush_every_must_be_positive")
    knowledge = generation.get("knowledge_yago")
    if not isinstance(knowledge, str) or not knowledge:
        raise ValueError("knowledge_yago_required")
    for field in ("knowledge_max_triples", "knowledge_max_edges"):
        value = generation.get(field, 1000000)
        if type(value) is not int or value < 1:
            raise ValueError(field + "_must_be_positive")
    lo = generation.get("knowledge_min_hops", 2)
    hi = generation.get("knowledge_max_hops", 3)
    if type(lo) is not int or type(hi) is not int or not 2 <= lo <= hi <= 3:
        raise ValueError("invalid_relation_hops")
    joint_probability = generation.get("joint_candidate_probability", 0.35)
    if type(joint_probability) not in (int, float) or not 0 <= joint_probability <= 1:
        raise ValueError("invalid_joint_candidate_probability")
    reference_probability = generation.get("reference_media_probability", 0.0)
    if type(reference_probability) not in (int, float) or not 0 <= reference_probability <= 1:
        raise ValueError("invalid_reference_media_probability")
    diagnostics = generation.get("diagnostics", False)
    if type(diagnostics) is not bool:
        raise ValueError("question_invalid_diagnostics")
    directory = output_dir or generation.get("output_dir")
    if not directory:
        raise ValueError("output_dir_required")

    return argparse.Namespace(
        scenes=None, output_dir=_path(directory), target=chosen_target,
        max_records=max_records, seed=generation["seed"],
        macro_task_range=macro_task_range,
        overwrite=False,
        flush_every=flush,
        knowledge_yago=_path(knowledge),
        knowledge_max_triples=generation.get("knowledge_max_triples", 1000000),
        knowledge_max_edges=generation.get("knowledge_max_edges", 250000),
        knowledge_min_hops=lo, knowledge_max_hops=hi,
        joint_candidate_probability=joint_probability,
        reference_media_probability=reference_probability,
        no_progress=False, verbose_progress=False, diagnostics=diagnostics,
        scenario_api_base=scenario.get("api_base"),
        scenario_model=scenario.get("model"),
        scenario_critic_api_base=scenario.get("critic_api_base"),
        scenario_critic_model=scenario.get("critic_model"),
        scenario_api_key_env=scenario.get("api_key_env"),
        scenario_critic_api_key_env=scenario.get("critic_api_key_env"),
        scenario_workers=scenario["workers"],
        scenario_max_revisions=scenario["max_revisions"],
        scenario_timeout=scenario["timeout"],
        scenario_author_enable_thinking=scenario.get("author_enable_thinking"),
        scenario_critic_enable_thinking=scenario.get("critic_enable_thinking"),
        scenario_author_max_tokens=scenario.get("author_max_tokens", 1500),
        scenario_critic_max_tokens=scenario.get("critic_max_tokens", 1000),
        question_api_base=question.get("api_base"),
        question_model=question.get("model"),
        question_critic_api_base=question.get("critic_api_base"),
        question_critic_model=question.get("critic_model"),
        question_api_key_env=question.get("api_key_env"),
        question_critic_api_key_env=question.get("critic_api_key_env"),
        question_author_temperature=author_model_config.get("temperature"),
        question_author_top_p=author_model_config.get("top_p"),
        question_critic_temperature=critic_model_config.get("temperature"),
        question_critic_top_p=critic_model_config.get("top_p"),
        question_workers=question["workers"],
        max_revisions=question["max_revisions"],
        question_timeout=question["timeout"],
        question_author_enable_thinking=question.get("author_enable_thinking"),
        question_critic_enable_thinking=question.get("critic_enable_thinking"),
        question_author_max_tokens=question.get("author_max_tokens", 1800),
        question_critic_max_tokens=question.get("critic_max_tokens", 1400),
    )
