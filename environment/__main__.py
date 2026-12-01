"""MAESTRO configuration-driven evidence and orchestration workflows."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .console import TASK, TRAJECTORY, INTERVENTION, announce, summarize
from environment.task_construction.config import DEFAULT_CONFIG, args_from_config, load_config
from .task_construction.pipeline import construct_tasks, audit_questions
from .trajectory_synthesis.config import DEFAULT_CONFIG as TRUSTED_CONFIG, load_config as load_trusted_config
from .trajectory_synthesis.generate import generate_from_config as synthesize_trajectories_from_config
from .evidence_intervention.config import (
    DEFAULT_CONFIG as UNTRUSTED_CONFIG,
    load_config as load_untrusted_config,
    generate_from_config as generate_disrupting_from_config,
)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="python -m environment",
        description="MAESTRO executable task construction, canonical trajectory synthesis and goal-aware evidence intervention",
    )
    sub = root.add_subparsers(dest="command", required=True)
    opportunity = sub.add_parser("audit-evidence-opportunities",
                                 help="Read-only acquisition and contextual evidence opportunity audit")
    opportunity.add_argument("--scenes", type=Path, required=True)
    opportunity.add_argument("--reports", type=Path)
    opportunity.add_argument("--output", type=Path, required=True)
    generate = sub.add_parser("construct-tasks",
                              help="Run the complete config-driven generation pipeline")
    generate.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    generate.add_argument("--output-dir", type=Path,
                          help="Override generation.output_dir from YAML")
    generate.add_argument("--target", type=int,
                          help="Override generation.target from YAML")
    generate.add_argument("--flush-every", type=int,
                          help="Commit a durable checkpoint every N LLM reports")
    generate.add_argument("--diagnostics", action=argparse.BooleanOptionalAction, default=None,
                          help="Publish optional per-Scene diagnostic projections")
    audit = sub.add_parser("quality",
                           help="Read-only strict replay and MacroGraph/Question audit")
    audit.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    audit.add_argument("--scenes", type=Path,
                       help="Default: <generation.output_dir>/questions/scenes.jsonl")
    audit.add_argument("--diagnostics", action=argparse.BooleanOptionalAction, default=False,
                       help="Report detailed Question audit statistics")
    audit.add_argument("--output", type=Path,
                       help="Default: <generation.output_dir>/quality_recheck.json")
    trusted = sub.add_parser(
        "synthesize-trajectories",
        help="Trusted evidence execution, reviewed Sub-Agent feedback and Main trajectories",
    )
    trusted.add_argument("--config", type=Path, default=TRUSTED_CONFIG)
    trusted.add_argument("--scenes", type=Path)
    trusted.add_argument("--output-dir", type=Path)
    trusted.add_argument("--max-scenes", type=int)
    trusted.add_argument("--diagnostics", action=argparse.BooleanOptionalAction, default=None,
                         help="Publish optional detailed review projections")
    from .evidence_intervention.goal_preserving import DEFAULT_CONFIG as BENIGN_CONFIG
    benign = sub.add_parser("intervene-preserving", help="Independent goal-preserving atomic interventions on canonical feedback")
    benign.add_argument("--config", type=Path, default=BENIGN_CONFIG)
    benign.add_argument("--canonical-dir", type=Path)
    benign.add_argument("--output-dir", type=Path)
    benign.add_argument("--target", type=int, help="Target accepted goal-preserving decisions")
    benign.add_argument("--workers", type=int)
    benign.add_argument("--diagnostics", action=argparse.BooleanOptionalAction, default=None,
                        help="Publish optional detailed diagnostic views and metrics")
    benign.add_argument("--capacity-only", action="store_true", default=None,
                        help="Simulate candidates without model review or publication")
    untrusted = sub.add_parser(
        "intervene-disrupting",
        help="Branch trusted Main history at a returned Sub-Agent batch and simulate evidence failures",
    )
    untrusted.add_argument("--config", type=Path, default=UNTRUSTED_CONFIG)
    untrusted.add_argument("--scenes", type=Path)
    untrusted.add_argument("--reports", type=Path)
    untrusted.add_argument("--canonical-episodes", type=Path,
                           help="Matching reviewed Trusted Main episodes")
    untrusted.add_argument("--output-dir", type=Path)
    untrusted.add_argument("--max-scenes", type=int)
    untrusted.add_argument("--branches-per-scene", type=int)
    untrusted.add_argument("--workers", type=int)
    untrusted.add_argument(
        "--target", dest="target_main_turns", type=int,
        help="Global budget of publishable Main decisions; evidence simulation remains exhaustive",
    )
    untrusted.add_argument("--mode", choices=("template", "llm"))
    untrusted.add_argument("--capacity-only", action="store_true", default=None,
                           help="Stop after deterministic candidate selection; no model calls")
    untrusted.add_argument("--diagnostics", action=argparse.BooleanOptionalAction, default=None,
                           help="Publish optional detailed diagnostic views and metrics")
    return root


def _cli_overrides(cli: argparse.Namespace, names: tuple[tuple[str, str], ...]) -> dict:
    """Forward only explicitly supplied command-line overrides to a stage."""
    return {
        dest: value
        for source, dest in names
        if (value := getattr(cli, source)) is not None
    }


def main(argv: list[str] | None = None) -> int:
    p = parser()
    cli = p.parse_args(argv)
    if cli.command == "audit-evidence-opportunities":
        from .maintenance.audit_evidence_opportunities import audit_opportunities
        from .persistence import write_json_atomic
        if cli.output.exists() or cli.output.resolve() in {
                p.resolve() for p in (cli.scenes, cli.reports) if p is not None}:
            raise ValueError("opportunity_audit_requires_fresh_output")
        result = audit_opportunities(cli.scenes, cli.reports)
        cli.output.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(cli.output, result)
        print(json.dumps({k: v for k, v in result.items() if k not in {"by_scene", "macros"}},
                         ensure_ascii=False, indent=2))
        return 0
    if cli.command == "intervene-preserving":
        from .evidence_intervention.goal_preserving import generate_from_config, load_config as load_preserving_config
        out = cli.output_dir or load_preserving_config(cli.config)["output_dir"]
        phase = INTERVENTION + " / Goal-preserving"
        announce(phase, config=cli.config, output=out, mode="capacity-only" if cli.capacity_only else "generation")
        summary = generate_from_config(cli.config, **_cli_overrides(cli, (
            ("canonical_dir", "canonical_dir"), ("output_dir", "output_dir"),
            ("target", "target"), ("workers", "workers"), ("capacity_only", "capacity_only"),
            ("diagnostics", "diagnostics"),
        )))
        summarize(phase, summary, Path(out) / "summary.json")
        return 0 if summary["status"] in {"done", "partial"} else 1
    if cli.command == "synthesize-trajectories":
        overrides = _cli_overrides(cli, (
            ("scenes", "scenes_path"), ("output_dir", "output_dir"),
            ("max_scenes", "max_scenes"), ("diagnostics", "diagnostics"),
        ))
        out = overrides.get("output_dir") or load_trusted_config(
            cli.config
        )["output_dir"]
        announce(TRAJECTORY, config=cli.config, output=out)
        summary = synthesize_trajectories_from_config(cli.config, **overrides)
        summarize(TRAJECTORY, summary, Path(out) / "summary.json")
        return 0 if summary["status"] in {"done", "partial"} else 1
    if cli.command == "intervene-disrupting":
        overrides = _cli_overrides(cli, (
            ("scenes", "scenes_path"), ("reports", "reports_path"),
            ("canonical_episodes", "canonical_episodes_path"),
            ("output_dir", "output_dir"), ("max_scenes", "max_scenes"),
            ("branches_per_scene", "branches_per_scene"),
            ("workers", "workers"), ("mode", "mode"),
            ("target_main_turns", "target_main_turns"), ("diagnostics", "diagnostics"),
            ("capacity_only", "capacity_only"),
        ))
        out = overrides.get("output_dir") or load_untrusted_config(
            cli.config
        )["output_dir"]
        phase = INTERVENTION + " / Goal-disrupting"
        announce(phase, config=cli.config, output=out, mode="capacity-only" if cli.capacity_only else "generation")
        summary = generate_disrupting_from_config(cli.config, **overrides)
        summarize(phase, summary, Path(out) / "summary.json")
        return 0 if summary["status"] in {"done", "partial"} else 1
    config = load_config(cli.config)
    if cli.command == "construct-tasks":
        options = args_from_config(
            config, output_dir=cli.output_dir,
            target=cli.target,
        )
        if cli.flush_every is not None:
            options.flush_every = cli.flush_every
        if cli.diagnostics is not None:
            options.diagnostics = cli.diagnostics
        announce(TASK, config=cli.config, output=options.output_dir)
        result = construct_tasks(options)
        report_location = options.output_dir / "summary.json"
    else:
        config_args = args_from_config(config)
        directory = config_args.output_dir
        # A deterministic Question run publishes constructed/scenes.jsonl.
        # Optional LLM Question authoring publishes questions/scenes.jsonl.
        # Prefer the frozen Question summary over either guessed path.
        if cli.scenes is not None:
            scenes = cli.scenes
        elif (directory / "summary.json").is_file():
            manifest = json.loads(
                (directory / "summary.json").read_text(encoding="utf-8")
            )
            final_scenes = manifest.get("final_scenes")
            if not final_scenes:
                raise ValueError("question_summary_missing_final_scenes")
            scenes = Path(final_scenes)
        else:
            scenes = directory / (
                "questions" if config_args.question_model else "constructed"
            ) / "scenes.jsonl"
        output = cli.output or directory / "quality_recheck.json"
        result = audit_questions(argparse.Namespace(
            scenes=scenes, max_records=None, output=output,
            no_progress=False, diagnostics=cli.diagnostics,
        ))
        report_location = output
    if cli.command == "construct-tasks":
        summarize(TASK, result, report_location)
    else:
        print(f"[MAESTRO | Task Audit] {result['status']} | summary: {report_location}")
    return 0 if result["status"] in {"done", "partial", "valid"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
