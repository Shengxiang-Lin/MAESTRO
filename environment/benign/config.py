"""Independent configuration for benign atomic evidence interventions."""
from __future__ import annotations

import json
from pathlib import Path
import yaml

from environment.authoring.clients import review_clients
from environment.data_export.source_io import settings_for
from environment.trusted.config import ROOT, _path, load_config as load_canonical_config
from .generate import generate_benign

DEFAULT_CONFIG = ROOT / "environment/configs/benign.yaml"


def load_config(path=DEFAULT_CONFIG):
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    required = {"input", "generation", "review"}
    if not isinstance(data, dict) or set(data) != required:
        raise ValueError("benign_invalid_config_sections")
    for section, keys in (
        ("input", {"canonical_dir"}),
        ("generation", {"output_dir", "target", "seed", "workers", "strategy"}),
        ("review", {"canonical_config"}),
    ):
        if not isinstance(data[section], dict) or (set(data[section]) != keys
                and not (section == "generation" and set(data[section]) == keys - {"strategy"})):
            raise ValueError("benign_invalid_config_section:" + section)
    return {
        "strategy": data["generation"].get("strategy", "goal_preserving"),
        "canonical_dir": _path(data["input"]["canonical_dir"]),
        "output_dir": _path(data["generation"]["output_dir"]),
        "target": data["generation"]["target"],
        "seed": data["generation"]["seed"],
        "workers": data["generation"]["workers"],
        "canonical_config": _path(data["review"]["canonical_config"]),
    }


def generate_from_config(path=DEFAULT_CONFIG, **overrides):
    cfg = load_config(path)
    for key, value in overrides.items():
        if key not in {"canonical_dir", "output_dir", "target", "workers", "capacity_only"}:
            raise ValueError("benign_unknown_override:" + key)
        if value is not None:
            cfg[key] = value
    root = _path(cfg["canonical_dir"])
    if type(cfg["target"]) is not int or cfg["target"] < 1:
        raise ValueError("benign_invalid_target")
    if type(cfg["workers"]) is not int or not 1 <= cfg["workers"] <= 64:
        raise ValueError("benign_invalid_workers")
    if type(cfg["seed"]) is not int:
        raise ValueError("benign_invalid_seed")
    canonical = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    if canonical["status"] not in {"done", "partial"}:
        raise ValueError("benign_requires_accepted_canonical")
    if cfg["strategy"] == "goal_preserving":
        from environment.untrusted.config import generate_from_config as generate_interventions
        output = _path(cfg["output_dir"])
        if (output.resolve() == root.resolve() or root.resolve() in output.resolve().parents
                or output.resolve() in root.resolve().parents):
            raise ValueError("benign_output_overlaps_canonical")
        # Independent pass over the same clean bank; no Stage 4 files read.
        return generate_interventions(
            scenes_path=root / "main/accepted_scenes.jsonl",
            reports_path=root / "subagent/subtasks.jsonl",
            clean_episodes_path=root / "main/episodes.jsonl",
            output_dir=output, target_main_turns=cfg["target"], max_scenes=None,
            seed=cfg["seed"], workers=cfg["workers"], mode="llm",
            impact_partition="goal_preserving", capacity_only=cfg.get("capacity_only", False))
    if cfg.get("capacity_only"):
        raise ValueError("capacity_only_requires_goal_preserving_strategy")
    if cfg["strategy"] != "truthful":
        raise ValueError("invalid_benign_strategy")
    rendering = settings_for(root / "main/main_turns.jsonl",
                             Path(canonical["source_scenes"]), "trusted")
    cfg_review = load_canonical_config(cfg["canonical_config"])
    def clients(prefix):
        return review_clients(
            api_base=cfg_review["api_base"], author_model=cfg_review["author_model"],
            critic_model=cfg_review["critic_model"], api_key_env=cfg_review["api_key_env"],
            temperature=cfg_review[prefix + "_temperature"],
            author_max_tokens=cfg_review[prefix + "_author_max_tokens"],
            critic_max_tokens=cfg_review[prefix + "_critic_max_tokens"],
            timeout=cfg_review["timeout"])
    author, critic = clients("main")
    _, report_critic = clients("subagent")
    return generate_benign(root, output_dir=_path(cfg["output_dir"]),
        target=cfg["target"], seed=cfg["seed"], workers=cfg["workers"],
        **rendering, report_critic=report_critic, author=author, critic=critic,
        max_revisions=cfg_review["main_max_revisions"])
