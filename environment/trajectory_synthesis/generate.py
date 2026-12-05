"""Canonical trajectory stage: executable Macro Oracle, reviewed reports, clean Main.

Internal subtasks remain separate audit/checkpoint domains, but only one
configuration and one maintained command own the complete trusted trajectory.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from environment.authoring.clients import review_clients
from .config import DEFAULT_CONFIG, _path, load_config
from .subagent.combined import generate_subagent_reports
from .main.generate_turns import generate_turns
from .main.thinking import publish_thinking


def _summary(path: Path, result: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    with temp.open("w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, ensure_ascii=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


def synthesize_trajectories(*, scenes_path: Path, output_dir: Path,
                     max_scenes: int | None, evidence_limit: int,
                     max_attempts: int, sub_model: str, model_alias: str,
                     api_base: str, author_model: str, critic_model: str,
                     api_key_env: str | None, timeout: int,
                     subagent_workers: int, subagent_max_revisions: int,
                     subagent_temperature: float,
                     subagent_author_max_tokens: int,
                     subagent_critic_max_tokens: int, flush_every: int,
                     main_workers: int, main_max_revisions: int,
                     main_temperature: float,
                     main_author_max_tokens: int,
                     main_critic_max_tokens: int,
                     subagent_clients: tuple | None = None,
                     main_clients: tuple | None = None,
                     diagnostics: bool = False,
                     subagent_author_enable_thinking: bool | None = None,
                     subagent_critic_enable_thinking: bool | None = None,
                     main_author_enable_thinking: bool | None = None,
                     main_critic_enable_thinking: bool | None = None) -> dict:
    """Execute the canonical trajectory workflow: evidence -> reports -> Main.

    Rejects missing/incomplete teacher reports from the Main reference. All
    downstream accepted-scene filtering remains in the existing Main builder.
    A failed Sub-Agent stage never creates spurious clean Main decisions.
    """
    scenes_path = Path(scenes_path).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    if not scenes_path.is_file():
        raise FileNotFoundError("trusted_missing_scene_bank:" + str(scenes_path))
    if scenes_path.parent == output_dir or scenes_path.parent == output_dir / "subagent":
        raise ValueError("trusted_output_must_not_overlap_scene_bank")
    report_dir, main_dir = output_dir / "subagent", output_dir / "main"
    if subagent_clients is None:
        subagent_clients = review_clients(
            api_base=api_base, author_model=author_model,
            critic_model=critic_model, api_key_env=api_key_env,
            temperature=subagent_temperature,
            author_max_tokens=subagent_author_max_tokens,
            critic_max_tokens=subagent_critic_max_tokens,
            author_enable_thinking=subagent_author_enable_thinking,
            critic_enable_thinking=subagent_critic_enable_thinking,
            timeout=timeout,
        )
    if main_clients is None:
        main_clients = review_clients(
            api_base=api_base, author_model=author_model,
            critic_model=critic_model, api_key_env=api_key_env,
            temperature=main_temperature,
            author_max_tokens=main_author_max_tokens,
            critic_max_tokens=main_critic_max_tokens,
            author_enable_thinking=main_author_enable_thinking,
            critic_enable_thinking=main_critic_enable_thinking,
            timeout=timeout,
        )
    if (len(subagent_clients) != 2 or not all(subagent_clients)
            or len(main_clients) != 2 or not all(main_clients)):
        raise ValueError("trusted_requires_independent_author_and_critic")
    report = generate_subagent_reports(
        scenes_path=scenes_path, output_dir=report_dir,
        evidence_limit=evidence_limit, strict_replay=True,
        max_scenes=max_scenes, no_progress=False,
        reporting_options={
            "output_dir": report_dir,
            "source_subtasks": report_dir / "oracle" / "subtasks.jsonl",
            "source_scene_index": report_dir / "oracle" / "scene_index.jsonl",
            "api_base": api_base, "model": author_model,
            "critic_model": critic_model, "api_key_env": api_key_env,
            "workers": subagent_workers,
            "max_revisions": subagent_max_revisions,
            "max_scenes": None, "timeout": timeout,
            "flush_every": flush_every, "overwrite": False,
            "diagnostics": diagnostics,
        },
        clients=subagent_clients,
    )
    base = {
        "pipeline": "maestro_trusted.v1",
        "source_scenes": str(scenes_path),
        "output_dir": str(output_dir),
        "subagent_dir": str(report_dir),
        "main_dir": str(main_dir),
        "subagent_status": report["status"],
        "subagent_accepted_scenes": report.get("accepted_scenes", 0),
        "subagent_summary": str(report_dir / "summary.json"),
    }
    if report["status"] not in {"done", "partial"} or (
        report.get("accepted_scenes", 0) < 1
    ):
        result = {**base, "status": "failed",
                  "reason": "no_reviewed_subagent_scenes"}
        _summary(output_dir / "summary.json", result)
        return result
    clean = generate_turns(
        scenes_path=scenes_path,
        reports_path=report_dir / "subtasks.jsonl",
        output_dir=main_dir, max_scenes=max_scenes,
        author=main_clients[0], critic=main_clients[1],
        max_revisions=main_max_revisions, max_attempts=max_attempts,
        sub_model=sub_model, model_alias=model_alias,
        author_model=author_model, critic_model=critic_model,
        workers=main_workers,
        overwrite=False, no_progress=False, verbose_progress=False,
    )
    status = (
        "failed" if clean["status"] not in {"done", "partial"}
        else "done" if report["status"] == clean["status"] == "done"
        else "partial"
    )
    result = {
        **base,
        "status": status,
        "main_status": clean["status"],
        "main_accepted_scenes": clean.get("accepted_scenes", 0),
        "main_summary": str(main_dir / "summary.json"),
        "accepted_scenes": str(main_dir / "accepted_scenes.jsonl"),
        "clean_episodes": str(main_dir / "episodes.jsonl"),
        "reports": str(report_dir / "subtasks.jsonl"),
    }
    if clean.get("accepted_scenes", 0):
        result["thinking"] = publish_thinking(scenes_path, report_dir / "subtasks.jsonl", main_dir)
    _summary(output_dir / "summary.json", result)
    return result


def generate_from_config(path: str | Path = DEFAULT_CONFIG, **overrides) -> dict:
    options = load_config(path)
    for key, value in overrides.items():
        if key not in options:
            raise ValueError("trusted_unknown_override:" + key)
        if value is not None:
            options[key] = value
    for key in ("scenes_path", "output_dir"):
        options[key] = _path(options[key])
    return synthesize_trajectories(**options)
