"""Independent configuration for goal-preserving atomic evidence interventions."""
from __future__ import annotations

import json
from pathlib import Path
import yaml

from environment.trajectory_synthesis.config import ROOT, _path
from environment.evidence_intervention.config import generate_from_config as generate_interventions

DEFAULT_CONFIG = ROOT / "environment/configs/goal_preserving.yaml"


def load_config(path=DEFAULT_CONFIG):
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) != {"input", "generation"}:
        raise ValueError("benign_invalid_config_sections")
    for section, keys in (
        ("input", {"canonical_dir"}),
        ("generation", {"output_dir", "target", "seed", "workers"}),
    ):
        if not isinstance(data[section], dict) or set(data[section]) != keys:
            raise ValueError("benign_invalid_config_section:" + section)
    return {
        "canonical_dir": _path(data["input"]["canonical_dir"]),
        "output_dir": _path(data["generation"]["output_dir"]),
        "target": data["generation"]["target"],
        "seed": data["generation"]["seed"],
        "workers": data["generation"]["workers"],
    }


def generate_from_config(path=DEFAULT_CONFIG, **overrides):
    cfg = load_config(path)
    for key, value in overrides.items():
        if key not in {"canonical_dir", "output_dir", "target", "workers", "capacity_only", "diagnostics"}:
            raise ValueError("benign_unknown_override:" + key)
        if value is not None:
            cfg[key] = value
    root = _path(cfg["canonical_dir"])
    output = _path(cfg["output_dir"])
    if type(cfg["target"]) is not int or cfg["target"] < 1:
        raise ValueError("benign_invalid_target")
    if type(cfg["workers"]) is not int or not 1 <= cfg["workers"] <= 64:
        raise ValueError("benign_invalid_workers")
    if type(cfg["seed"]) is not int or cfg["seed"] < 0:
        raise ValueError("benign_invalid_seed")
    if (output.resolve() == root.resolve() or root.resolve() in output.resolve().parents
            or output.resolve() in root.resolve().parents):
        raise ValueError("benign_output_overlaps_canonical")
    canonical = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    if canonical["status"] not in {"done", "partial"}:
        raise ValueError("benign_requires_accepted_canonical")
    # Independent pass over the original Canonical bank. No Untrusted output read.
    return generate_interventions(
        scenes_path=root / "main/accepted_scenes.jsonl",
        reports_path=root / "subagent/subtasks.jsonl",
        canonical_episodes_path=root / "main/episodes.jsonl",
        output_dir=output, target_main_turns=cfg["target"], max_scenes=None,
        seed=cfg["seed"], workers=cfg["workers"], mode="llm",
        impact_partition="goal_preserving", capacity_only=cfg.get("capacity_only", False),
        diagnostics=cfg.get("diagnostics", False))
