"""Stream and resume reviewed Main-Agent turn datasets from Stage 1/2.

A per-scene atomic journal is the crash-safe source of truth. Public
turns/episodes and PRIVATE alignment files are reconstructed from journals.
No scenario failed by an LLM Critic is silently turned into a pass.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
from threading import current_thread

from tqdm import tqdm

from environment.persistence import (
    read_jsonl, file_digest as _digest, write_json_atomic as _dump_json,
    write_jsonl_atomic as _write_jsonl,
)
from .trajectory_builder import build_canonical_episode, build_episode


def _signature(scenes: Path, reports: Path, *, max_scenes, sub_model,
               model_alias, max_attempts, max_revisions, mode,
               author_model, critic_model, freeze_dispatch, public_goal_resolution=False) -> dict:
    root = Path(__file__).parent
    tracked = (
        "../../evidence_semantics/policy.py", "../../evidence_semantics/support.py",
        "../../evidence_semantics/decision.py", "../../evidence_semantics/completion_contract.py", "../../evidence_semantics/support_trace.py",
        "../../evidence_semantics/alternatives.py", "../../evidence_semantics/diagnostics.py", "../../evidence_semantics/materialized_support.py", "../../evidence_semantics/rationale_claims.py",
        "trajectory_builder.py", "action_author.py", "task_contract.py",
        "action_prompts.py", "action_assignment.py", "action_review.py", "action_validation.py",
        "reasoning_fidelity.py", "prompt_renderer.py", "generate_turns.py",
        "../../decision_supervision.py", "../../persistence.py",
        "../../evidence_intervention/inspection/visible_claim_extraction.py",
        "../../evidence_intervention/inspection/public_goal.py",
        "../../evidence_intervention/inspection/goal_assessment.py",
        "../../evidence_intervention/inspection/historical_completion.py",
        "../../evidence_intervention/inspection/joint_evidence.py",
        "../../task_construction/execution/program_ir.py",
        "../subagent/public_surface.py",
        "../../task_construction/execution/evidence_tools.py",
        "../../../orchestra/base_main_agent.py",
        "../../../orchestra/prompts/omnigaia.py",
        "../../../benchmark/omnigaia/tools/google_search.py",
        "../../../benchmark/omnigaia/tools/extract_url_jina.py",
        "../../../benchmark/omnigaia/tools/multimodal_toolkit.py",
        "../../../benchmark/omnigaia/tools/audio_analysis.py",
        "../../../benchmark/omnigaia/tools/video_analysis.py",
        "../../../benchmark/omnigaia/tools/execute_code.py",
    )
    return {
        "scenes_sha256": _digest(scenes),
        "reports_sha256": _digest(reports),
        "code_sha256": {p: _digest(root / p) for p in tracked},
        "max_scenes": max_scenes,
        "sub_model": sub_model,
        "model_alias": model_alias,
        "max_attempts": max_attempts,
        "max_revisions": max_revisions,
        "freeze_dispatch": freeze_dispatch,
        "public_goal_resolution": public_goal_resolution,
        "mode": mode,
        "author_model": author_model,
        "critic_model": critic_model,
    }


def _round_directory(journal: Path, index: int) -> Path:
    """Incomplete rounds never enter the published training dataset."""
    return journal / f"{index:06d}.rounds"


def _load_rounds(directory: Path, *, task_id: str) -> list[dict]:
    if not directory.exists():
        return []
    if not directory.is_dir():
        raise RuntimeError("trusted_main_checkpoint_path_not_directory")
    paths = sorted(directory.glob("round-*.json"))
    saved = []
    for number, path in enumerate(paths, 1):
        if path.name != f"round-{number:04d}.json":
            raise RuntimeError("trusted_main_checkpoint_round_gap_or_bad_name")
        row = json.loads(path.read_text(encoding="utf-8"))
        if (row.get("round") != number
                or row.get("turn", {}).get("task_id") != task_id):
            raise RuntimeError("trusted_main_checkpoint_wrong_round_or_scene")
        saved.append(row)
    return saved


def _save_round(directory: Path, checkpoint: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"round-{checkpoint['round']:04d}.json"
    if path.exists():
        raise RuntimeError("trusted_main_checkpoint_would_overwrite_existing_round")
    _dump_json(path, checkpoint)


def _append_jsonl(path: Path, records: list[dict]) -> None:
    """Publish complete episodes incrementally; journals repair torn appends."""
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        for item in records:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _rebuild_publication(
    scenes: list[dict], journal: Path, output_dir: Path,
) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """Scene journals are authoritative across interrupted multi-file appends."""
    episodes, turns, private, failures = [], [], [], []
    accepted_scenes = []
    for index, scene in enumerate(scenes):
        file = journal / f"{index:06d}.json"
        if not file.is_file():
            continue
        saved = json.loads(file.read_text(encoding="utf-8"))
        if saved.get("task_id") != scene["task_id"]:
            raise RuntimeError("trusted_main_journal_scene_order_changed")
        if saved["status"]["status"] == "accepted":
            accepted_scenes.append(scene)
            episodes.append(saved["episode"])
            turns.extend(saved["turns"])
            private.extend(saved["private_audit"])
        else:
            failures.append({
                "task_id": scene["task_id"], **saved["status"],
            })
    # Untrusted must consume only Scenes with accepted reviewed Clean References.
    # This prevents partial Trusted Main batches from producing missing-reference
    # rejections just because the original Question source is larger.
    _write_jsonl(output_dir / "accepted_scenes.jsonl", accepted_scenes)
    _write_jsonl(output_dir / "episodes.jsonl", episodes)
    _write_jsonl(output_dir / "main_turns.jsonl", turns)
    _write_jsonl(output_dir / "private" / "teacher_alignment.jsonl", private)
    _write_jsonl(output_dir / "failed.jsonl", failures)
    return episodes, turns, private, failures



def _select_reviewed_subagent_scenes(
    question_scenes: list[dict], subagent_reports: dict[str, list[dict]],
    *, max_scenes: int | None,
) -> tuple[list[dict], dict[str, int]]:
    """Choose complete, reviewed Trusted Sub-Agent Scenes in original Question order.

    Trusted Sub-Agent publishes a whole Scene atomically, so absent/incomplete reports
    mean *not eligible*, not a Trusted Main rejection. The stricter replay, source,
    and evidence checks still run inside build_episode for every selected
    Scene; this lightweight filter is not a replacement for validation.
    """
    selected: list[dict] = []
    counts = Counter()
    for scene in question_scenes:
        rows = subagent_reports.get(scene["task_id"], [])
        if not rows:
            counts["no_published_subagent_reports"] += 1
            continue
        expected = [
            task_id for wave in scene["macro_graph"]["reference_waves"]
            for task_id in wave
        ]
        ids = [row.get("macro_task_id") for row in rows]
        # Do not silently treat malformed/duplicate published reports as a
        # legitimate Trusted Sub-Agent failure. Duplicates indicate a corrupt bank.
        if len(ids) != len(set(ids)):
            raise ValueError(
                "trusted_main_duplicate_subagent_macro_report:" + scene["task_id"]
            )
        if len(ids) != len(expected) or set(ids) != set(expected):
            counts["incomplete_subagent_reports"] += 1
            continue
        if any(
            not isinstance(row.get("report_authoring"), dict)
            or row["report_authoring"].get("status") != "accepted"
            for row in rows
        ):
            counts["unreviewed_subagent_reports"] += 1
            continue
        counts["eligible_subagent_scenes"] += 1
        if max_scenes is None or len(selected) < max_scenes:
            selected.append(scene)
    counts["question_scenes"] = len(question_scenes)
    counts["selected_main_scenes"] = len(selected)
    counts["skipped_without_reviewed_subagent"] = (
        counts["no_published_subagent_reports"]
        + counts["incomplete_subagent_reports"]
        + counts["unreviewed_subagent_reports"]
    )
    return selected, dict(counts)


def generate_turns(
    *, scenes_path: Path, reports_path: Path, output_dir: Path,
    max_scenes: int | None = None,
    author=None, critic=None, max_revisions: int = 2,
    max_attempts: int = 10, sub_model: str = "qwen3-8b",
    model_alias: str = "model_1",
    author_model: str | None = None, critic_model: str | None = None,
    overwrite: bool = False, no_progress: bool = False,
    verbose_progress: bool = False, workers: int = 16,
) -> dict:
    """Generate current Canonical turns; no historical policy options."""
    return _generate_turns(
        scenes_path=scenes_path, reports_path=reports_path, output_dir=output_dir,
        max_scenes=max_scenes, author=author, critic=critic,
        max_revisions=max_revisions, max_attempts=max_attempts, sub_model=sub_model,
        model_alias=model_alias, author_model=author_model, critic_model=critic_model,
        overwrite=overwrite, no_progress=no_progress, verbose_progress=verbose_progress,
        workers=workers, freeze_dispatch=True, episode_builder=build_canonical_episode,
    )


def generate_historical_turns(**kwargs) -> dict:
    """Reproduce historical fixture schedules; never called by production CLI."""
    return _generate_turns(episode_builder=build_episode, **kwargs)


def _generate_turns(
    *, scenes_path: Path, reports_path: Path, output_dir: Path,
    max_scenes: int | None = None,
    author=None, critic=None, max_revisions: int = 2,
    max_attempts: int = 10, sub_model: str = "qwen3-8b",
    model_alias: str = "model_1",
    author_model: str | None = None,
    critic_model: str | None = None,
    overwrite: bool = False, no_progress: bool = False,
    verbose_progress: bool = False, workers: int = 16,
    freeze_dispatch: bool = False,
    episode_builder,
) -> dict:
    current_policy = episode_builder is build_canonical_episode
    scenes_path, reports_path = Path(scenes_path), Path(reports_path)
    output_dir = Path(output_dir)
    from environment.input_validation import require_input_files
    require_input_files("trusted_main", question_scenes=scenes_path,
                        reviewed_subagent_reports=reports_path)
    if max_scenes is not None and (
        type(max_scenes) is not int or max_scenes < 1
    ):
        raise ValueError("trusted_main_max_scenes_must_be_positive")
    if type(max_revisions) is not int or not 0 <= max_revisions <= 8:
        raise ValueError("trusted_main_max_revisions_must_be_0_to_8")
    if bool(author) != bool(critic):
        raise ValueError("trusted_main_requires_both_author_and_critic")
    if type(freeze_dispatch) is not bool:
        raise ValueError("trusted_main_freeze_dispatch_must_be_boolean")
    if type(workers) is not int or not 1 <= workers <= 64:
        raise ValueError("trusted_main_workers_must_be_between_1_and_64")
    mode = "llm_reviewed" if author is not None else "template"
    # Selection is based on Trusted Sub-Agent PUBLISHED whole-Scene reports, not
    # Question row positions. max_scenes counts eligible Trusted Sub-Agent Scenes.
    question_rows = read_jsonl(scenes_path)
    question_ids = [row["task_id"] for row in question_rows]
    if len(set(question_ids)) != len(question_ids):
        raise ValueError("trusted_main_duplicate_scene_task_id")
    reports = defaultdict(list)
    for row in read_jsonl(reports_path):
        reports[row["scene_task_id"]].append(row)
    scene_rows, selection = _select_reviewed_subagent_scenes(
        question_rows, reports, max_scenes=max_scenes,
    )
    if not scene_rows:
        raise ValueError("trusted_main_no_complete_accepted_subagent_scenes")
    signature = _signature(
        scenes_path, reports_path, max_scenes=max_scenes,
        sub_model=sub_model, model_alias=model_alias,
        max_attempts=max_attempts, max_revisions=max_revisions, mode=mode,
        author_model=author_model, critic_model=critic_model,
        freeze_dispatch=freeze_dispatch, public_goal_resolution=current_policy,
    )
    if output_dir.exists() and overwrite:
        if output_dir.resolve() in {
            scenes_path.parent.resolve(), reports_path.parent.resolve(),
            scenes_path.resolve(), reports_path.resolve(),
        }:
            raise ValueError("trusted_main_output_overwrites_input")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = output_dir / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != signature:
            raise ValueError("trusted_main_resume_input_or_code_signature_mismatch")
    elif any(output_dir.iterdir()):
        raise ValueError("trusted_main_existing_output_without_manifest")
    else:
        _dump_json(manifest, signature)
    journal = output_dir / "journal"
    journal.mkdir(exist_ok=True)
    # Only the coordinator writes shared public JSONL files. Each worker
    # owns one Scene's round checkpoints and final atomic Scene journal.
    # This isolates concurrent generation from publication, and preserves
    # the prior restart contract for partially completed episodes.
    old_episodes, old_turns, _, old_failures = _rebuild_publication(
        scene_rows, journal, output_dir,
    )
    counts = Counter({"accepted": len(old_episodes),
                      "rejected": len(old_failures)})
    # Only turns from fully accepted Episodes are public reviewed-turn samples.
    published_turns = len(old_turns)
    pending = [
        (i, scene) for i, scene in enumerate(scene_rows)
        if not (journal / f"{i:06d}.json").is_file()
    ]

    def process_scene(i: int, scene: dict):
        """Execute a whole Scene serially inside one independent worker."""
        task_id = scene["task_id"]
        filename = journal / f"{i:06d}.json"
        rounds_dir = _round_directory(journal, i)
        saved_rounds = _load_rounds(rounds_dir, task_id=task_id)
        round_bar = None

        def on_episode_start(total: int, restored: int) -> None:
            nonlocal round_bar
            # Distinct ThreadPoolExecutor worker threads keep stable tqdm
            # positions; previous scenes can reuse the same line.
            slot = int(current_thread().name.rsplit("_", 1)[1])
            if verbose_progress and not no_progress:
                round_bar = tqdm(
                    total=total, initial=restored,
                    desc=f"  Worker {slot + 1}: scene {i + 1}/{len(scene_rows)}",
                    unit="round", position=slot + 1, leave=False,
                )

        def on_round(checkpoint: dict) -> None:
            # Persist before issuing any subsequent Author/Critic requests.
            _save_round(rounds_dir, checkpoint)
            if round_bar is not None:
                round_bar.update(1)

        try:
            try:
                episode, turns, alignments, status = episode_builder(
                    scene, reports[task_id],
                    author=author, critic=critic,
                    max_revisions=max_revisions, max_attempts=max_attempts,
                    sub_model=sub_model, model_alias=model_alias,
                    resume_rounds=saved_rounds, on_round=on_round,
                    on_episode_start=on_episode_start,
                    **({} if current_policy else {"freeze_dispatch": freeze_dispatch}),
                )
            except (ValueError, KeyError, TypeError) as exc:
                episode, turns, alignments = None, [], []
                status = {
                    "status": "rejected",
                    "cause": "validation_error",
                    "error": str(exc)[:250],
                }
        finally:
            if round_bar is not None:
                round_bar.close()

        data = {
            "task_id": task_id, "status": status,
            "episode": episode, "turns": turns,
            "private_audit": alignments,
        }
        # Crash-safe per-scene commit. Nothing incomplete is published.
        _dump_json(filename, data)
        return i, data

    def write_live_summary() -> None:
        # Persist compact run-level counters after *each* completed Scene,
        # including while other workers are still generating round decisions.
        current = len(scene_rows) - len(pending) + completed_now
        _dump_json(output_dir / "summary.json", {
            "status": "running" if current < len(scene_rows) else "finalizing",
            "pipeline": "maestro.trusted_main",
            "mode": mode,
            "workers": workers,
            "requested_scenes": len(scene_rows),
            "subagent_selection": selection,
            "processed_scenes": current,
            "accepted_scenes": counts["accepted"],
            "rejected_scenes": counts["rejected"],
            "written_scenes": counts["accepted"] + counts["rejected"],
            "main_training_turns": published_turns,
            "public_turns": str(output_dir / "main_turns.jsonl"),
            "failed": str(output_dir / "failed.jsonl"),
        })

    completed_now = 0
    write_live_summary()
    with tqdm(total=len(scene_rows), initial=len(scene_rows) - len(pending),
              desc="[Trajectory] Main orchestration", unit="scene", position=0,
              dynamic_ncols=True, disable=no_progress) as outer:
        def update_progress() -> None:
            # Match Trusted Sub-Agent's live accepted/rejected/written counters.
            # "written" counts committed Scenes, while "turns" counts
            # publishable Main decisions from accepted complete Episodes.
            outer.set_postfix({
                "accepted": counts["accepted"],
                "rejected": counts["rejected"],
                "written": counts["accepted"] + counts["rejected"],
                "turns": published_turns,
            })

        update_progress()
        # LLM calls in different Scenes overlap; rounds within one Scene do not.
        # The standard OpenAICompatibleBackend keeps no per-request mutable
        # state and can be shared between workers.
        with ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="base-orchestration",
        ) as pool:
            futures = {
                pool.submit(process_scene, i, scene): i
                for i, scene in pending
            }
            for future in as_completed(futures):
                i, data = future.result()  # Surface corrupt journals/fatal errors.
                status = data["status"]
                if status["status"] == "accepted":
                    _append_jsonl(
                        output_dir / "episodes.jsonl", [data["episode"]],
                    )
                    _append_jsonl(
                        output_dir / "main_turns.jsonl", data["turns"],
                    )
                    _append_jsonl(
                        output_dir / "private" / "teacher_alignment.jsonl",
                        data["private_audit"],
                    )
                    published_turns += len(data["turns"])
                else:
                    _append_jsonl(output_dir / "failed.jsonl", [
                        {"task_id": data["task_id"], **status},
                    ])
                counts[status["status"]] += 1
                completed_now += 1
                outer.update(1)
                update_progress()
                write_live_summary()

    # Normalize all published outputs from atomic scene journals. A restart
    # does this on entry too, so torn appends cannot duplicate any samples.
    episodes, turns, private, failures = _rebuild_publication(
        scene_rows, journal, output_dir,
    )
    action_counts = Counter(row["output"]["action"] for row in turns)
    failure_causes = Counter(
        row.get("cause", "unknown") for row in failures
    )
    failure_stages = Counter()
    guard_issues = Counter()
    for failure in failures:
        for attempt in failure.get("authoring", {}).get("failures", []):
            failure_stages[attempt.get("stage", "unknown")] += 1
            guard_issues.update(attempt.get("errors") or [])
    fidelity_rows = [
        row for row in private
        if row.get("action") == "delegate_task"
        and row.get("reasoning_fidelity_checked") is True
    ]
    fidelity_issues = Counter(
        code
        for row in fidelity_rows
        for failed in row.get("authoring", {}).get(
            "reasoning_fidelity_rejections", []
        )
        for code in failed.get("errors", [])
    )
    completion_modes = Counter(
        row.get("authoring", {}).get("mode", "unknown")
        for row in private if row.get("action") == "complete"
    )
    shortcut_count = sum(
        bool(row.get("visible_answer_shortcut"))
        for row in private if row.get("action") == "complete"
    )
    delegate_modes = Counter(row.get("authoring", {}).get("mode", "unknown")
                             for row in private if row.get("action") == "delegate_task")
    delegate_attempt_stages = Counter(failed.get("stage", "unknown")
        for row in private if row.get("action") == "delegate_task"
        for failed in row.get("authoring", {}).get("failures", []))
    nonreviewed_scene_ids = {row["task_id"] for row in private
        if not row.get("authoring", {}).get("mode", "").startswith("llm_reviewed")}
    summary = {
        "status": "done" if not failures else "partial",
        "pipeline": "maestro.trusted_main",
        "mode": mode,
        "workers": workers,
        "requested_scenes": len(scene_rows),
        "subagent_selection": selection,
        "accepted_scenes": len(episodes),
        "rejected_scenes": len(failures),
        "rejection_causes": dict(failure_causes),
        "rejection_attempt_stages": dict(failure_stages),
        "guard_errors_across_attempts": dict(guard_issues),
        "main_training_turns": len(turns),
        "actions": dict(action_counts),
        "completion_generation_modes": dict(completion_modes),
        "delegate_generation_modes": dict(delegate_modes),
        "delegate_attempt_stages": dict(delegate_attempt_stages),
        "clean_trajectory_completion_rate": len(episodes) / max(1, len(scene_rows)),
        "llm_reviewed_delegate_rate": sum(v for k, v in delegate_modes.items()
            if k.startswith("llm_reviewed")) / max(1, sum(delegate_modes.values())),
        "llm_reviewed_naturalized_delegate_turns": sum(
            row.get("action") == "delegate_task"
            and row.get("authoring", {}).get("mode", "").startswith("llm_reviewed")
            and bool(row.get("authoring", {}).get("naturalized_task_prose")) for row in private),
        "delegate_prose_generation_modes": dict(Counter(
            row.get("authoring", {}).get("prose_generation_mode", "original_reviewed")
            for row in private if row.get("action") == "delegate_task")),
        "fully_llm_reviewed_scenes": len(episodes) - len(nonreviewed_scene_ids),
        "visible_answer_shortcuts": shortcut_count,
        "reasoning_fidelity_checked_delegate_turns": len(fidelity_rows),
        "reasoning_fidelity_guard_rejections": dict(fidelity_issues),
        "reasoning_fidelity_revised_delegate_turns": sum(
            bool(row.get("authoring", {}).get("reasoning_fidelity_rejections"))
            for row in fidelity_rows
        ),
        "mean_turns_per_scene": round(
            len(turns) / max(1, len(episodes)), 3
        ),
        "parallel_delegation_rounds": sum(
            row["output"]["action"] == "delegate_task"
            and len(row["output"]["params"]["tasks"]) > 1
            for row in turns
        ),
        "public_turns": str(output_dir / "main_turns.jsonl"),
        "public_episodes": str(output_dir / "episodes.jsonl"),
        "accepted_scenes_file": str(output_dir / "accepted_scenes.jsonl"),
        "private_teacher_alignment": str(
            output_dir / "private" / "teacher_alignment.jsonl"
        ),
        "failed": str(output_dir / "failed.jsonl"),
        "input_storage": "cumulative_o1_subtask_history_only",
        "prompt_reconstruction": "scene + round + manifest + baseline_o1_renderer",
        "checkpoint_granularity": "main_decision_round",
        "publication_granularity": "complete_episode",
        "limitations": [
            "Teacher-controlled, successful trusted trajectories are not Main-Agent online rollouts.",
            "Template mode is a deterministic format baseline, not independently reviewed natural language.",
            "The actual O1 prompt/history renderer is reused; simulated workspace tools are declarative, never executed.",
            "Gold DAG and Oracle results are excluded from the public per-turn input and output.",
        ],
    }
    _dump_json(output_dir / "summary.json", summary)
    return summary
