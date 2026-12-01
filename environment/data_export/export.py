"""Export MAESTRO method-agnostic paired Cases and Main decisions.

This environment layer publishes *unsplit* JSONL and source provenance only.
Every baseline owns its own filtering, Scene split and trainer-specific format.
Private gold/reward state never enters the policy prompt.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import shutil

from tqdm.auto import tqdm

from environment.persistence import write_json_atomic, write_jsonl_atomic

from environment.supervision.decisions import _build_decisions, DECISION_SCHEMA, LABEL_SCHEMA
from environment.trajectory_synthesis.main.trajectory_builder import _answer_text
from .source_io import digest, read_jsonl, settings_for
from .audit import audit_dataset, audit_output
from .private_context import publish_private_context
from .canonical_reward_replay import collect_canonical_rewards
from environment.evidence_intervention.rewards.decision_reward_state import SCHEMA as REWARD_SCHEMA
from .pairing import annotate_and_pair, VIEW_FILES, PAIR_VIEW, PAIR_SCHEMA
from .cases import CASE_LAYOUT

CASE_SCHEMA = "maestro.orchestration_case"
DATASET_SCHEMA = "maestro.orchestration_dataset"


def _sha(value) -> str:
    return sha256(json.dumps(
        value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")).hexdigest()


def _index(items, field, description):
    result = {}
    for row in items:
        key = row.get(field)
        if not isinstance(key, str) or not key or key in result:
            raise ValueError("missing_or_duplicate_" + description)
        result[key] = row
    return result


def _write_jsonl(path: Path, rows, *, progress: bool = False) -> None:
    with tqdm(rows, total=len(rows), desc=f"Write {path.name}",
              unit="row", disable=not progress, leave=False) as bar:
        write_jsonl_atomic(path, bar)


def _write_json(path: Path, data) -> None:
    write_json_atomic(path, data, trailing_newline=True)


def _check_clean(clean: dict, scene_id: str, scene: dict):
    if (clean.get("task_id") != scene_id
            or clean.get("question") != scene.get("question")
            or clean.get("trusted_subagent_feedback") is not True
            or not isinstance(clean.get("trajectory"), list)
            or not clean["trajectory"]):
        raise ValueError("invalid_trusted_clean_episode:" + scene_id)
    ref = clean.get("clean_reference_id")
    if not isinstance(ref, str) or not ref:
        raise ValueError("missing_trusted_clean_reference_id")
    return ref


def _accepted_scene_input_path(
    canonical_turns_path: Path,
    scenes: dict[str, dict], clean: dict[str, dict],
) -> Path:
    """Require the exact Trusted accepted Scene bank used by Untrusted."""
    accepted_path = Path(canonical_turns_path).parent / "accepted_scenes.jsonl"
    if not accepted_path.is_file():
        raise FileNotFoundError("trusted_accepted_scenes_missing:" + str(accepted_path))
    accepted = _index(read_jsonl(accepted_path), "task_id",
                      "trusted_accepted_scene")
    if (set(accepted) != set(clean)
            or any(sid not in scenes or accepted[sid] != scenes[sid]
                   for sid in accepted)):
        raise ValueError("trusted_accepted_scenes_differ_from_clean_bank")
    return accepted_path


def _case_for_clean(scene: dict, episode: dict):
    return {
        "schema": CASE_SCHEMA, "case_id": "clean:" + scene["task_id"],
        "scene_id": scene["task_id"],
        "question": scene["question"],
        "clean_reference_id": episode["clean_reference_id"],
        "kind": "clean",
        "clean": deepcopy(episode),
        "untrusted": None,
        "fault": {"atoms": [], "applied_events": []},
        "recovery": {
            "publication_status": "accepted",
            "execution_outcome": "clean_completed",
            "globally_recovered": None,
            "observable_issues": [],
            "main_decisions": [],
            "invalidations": [],
            "revalidations": [],
        },
    }


def _case_for_branch(
    scene: dict, clean: dict, entry: dict, journal: dict, *,
    published: bool,
):
    scenario_id = entry["round_sample_id"]
    audit = journal.get("private_audit") or {}
    ep = journal.get("episode")
    if not isinstance(ep, dict):
        return None
    if (journal.get("task_id") != scene["task_id"]
            or journal.get("round_sample_id") != scenario_id
            or ep.get("task_id") != scene["task_id"]
            or ep.get("branch_round") != entry["main_decision_round"]):
        raise ValueError("untrusted_journal_identity_mismatch:" + scenario_id)
    if ep.get("clean_reference_id") != clean["clean_reference_id"]:
        raise ValueError("untrusted_clean_reference_mismatch:" + scenario_id)
    recorded = (audit.get("clean_reference_identity") or {}).get(
        "clean_reference_id"
    )
    if recorded is not None and recorded != clean["clean_reference_id"]:
        raise ValueError("untrusted_private_clean_identity_mismatch")
    if published and journal.get("status") != "single_turn_accepted":
        raise ValueError("untrusted_published_case_not_accepted")
    if published and audit.get("parallel_batches_verified") is not True:
        raise ValueError("untrusted_published_case_not_dependency_safe")
    from environment.evidence_intervention.scenario.single_turn_selection import current_public_witness
    from environment.evidence_intervention.scenario.observable_scenarios import classify_observable_scenario
    issues, conflicts = current_public_witness(audit, entry["main_decision_round"])
    observable_scenario = classify_observable_scenario(issues, conflicts)
    invalidations = (audit.get("runtime") or {}).get("invalidations") or []
    return {
        "schema": CASE_SCHEMA,
        "case_id": scenario_id,
        "scene_id": scene["task_id"],
        "question": scene["question"],
        "clean_reference_id": clean["clean_reference_id"],
        "kind": "fault_injected",
        "clean_case_id": "clean:" + scene["task_id"],
        "untrusted": {
            "episode": deepcopy(ep),
            "fork_round": entry["main_decision_round"],
            "scenario_blueprint": entry.get("scenario_blueprint"),
            "observable_scenario": observable_scenario,
            "publication_status": journal.get("status"),
        },
        # All of this belongs in the private paired Case, not in prompts.
        "fault": {
            "atoms": deepcopy(
                (audit.get("event_scenario") or {}).get("fault_atoms")
                or audit.get("faults") or []
            ),
            "applied_events": deepcopy(audit.get("fault_events_applied") or []),
            "injection_details": deepcopy(audit.get("faults") or []),
        },
        "recovery": {
            "publication_status": journal.get("status"),
            "execution_outcome": audit.get("execution_outcome"),
            "decision_accepted": published,
            # Single-turn publication validates the next decision only; it
            # never executes the pending Sub-Agent batch or proves recovery.
            "globally_recovered": None,
            "observable_issues": deepcopy(
                audit.get("observable_issue_snapshots") or []
            ),
            "main_decisions": [{
                "round": row.get("round"),
                "decision_kind": row.get("decision_kind"),
                "task_ids": row.get("task_ids", []),
                "mode": row.get("mode"),
            } for row in audit.get("decision_audit") or []],
            "invalidations": deepcopy(invalidations),
            "revalidations": deepcopy(
                (audit.get("runtime") or {}).get("revalidations") or []
            ),
        },
    }


def _untrusted_cases(goal_disrupting_dir: Path, scenes: dict, clean: dict,
                  *, progress: bool = False):
    index_path = goal_disrupting_dir / "round_index.jsonl"
    if not index_path.is_file():
        raise FileNotFoundError("untrusted_round_index_missing:" + str(index_path))
    published = _index(
        read_jsonl(goal_disrupting_dir / "episodes.jsonl", progress=progress,
                   desc="Read Untrusted episodes"),
        "round_sample_id", "untrusted_published_episode",
    )
    cases, seen = [], set()
    status_counts = Counter()
    entries = read_jsonl(index_path, progress=progress, desc="Read Untrusted candidate index")
    bar = tqdm(enumerate(entries), total=len(entries), desc="Untrusted Cases",
               unit="case", disable=not progress, mininterval=0.5)
    def update_counts(number: int) -> None:
        if progress and ((number + 1) % 128 == 0 or number + 1 == len(entries)):
            bar.set_postfix(
                accepted=status_counts["accepted"],
                diagnostic=status_counts["diagnostic"],
                skipped=(status_counts["screened_out"] +
                         status_counts["missing_final_journal"] +
                         status_counts["no_episode"]),
                refresh=number + 1 == len(entries),
            )

    for number, item in bar:
        case_id = item["round_sample_id"]
        if case_id in seen:
            raise ValueError("duplicate_untrusted_round_index_case")
        seen.add(case_id)
        journal_path = goal_disrupting_dir / "journal" / f"{number:06d}.json"
        if not journal_path.is_file():
            status_counts["missing_final_journal"] += 1
            update_counts(number)
            continue
        data = json.loads(journal_path.read_text(encoding="utf-8"))
        if data.get("status") == "not_selected_for_language_review":
            # Stage4A may enumerate thousands of legitimate alternatives,
            # but these were not reviewed as trainable complete Episodes.
            status_counts["screened_out"] += 1
            update_counts(number)
            continue
        scene_id = item["question_id"]
        if scene_id not in scenes or scene_id not in clean:
            raise ValueError("untrusted_scene_without_clean_pair:" + scene_id)
        case = _case_for_branch(
            scenes[scene_id], clean[scene_id], item, data,
            published=case_id in published,
        )
        if case is not None:
            cases.append(case)
            status_counts["accepted" if case_id in published
                          else "diagnostic"] += 1
        else:
            status_counts["no_episode"] += 1
        update_counts(number)
    if not set(published) <= {
        c["case_id"] for c in cases if c["recovery"]["decision_accepted"]
    }:
        raise ValueError("unmatched_untrusted_published_episodes")
    return cases, status_counts



def export_dataset(
    *, scenes_path: Path, canonical_episodes_path: Path,
    canonical_turns_path: Path, goal_disrupting_dir: Path, output_dir: Path,
    overwrite: bool = False, strict_conflicts: bool = False,
    progress: bool = False,
    canonical_reports_path: Path,
    goal_preserving_path: Path | None = None,
) -> dict:
    paths = [Path(p) for p in (
        scenes_path, canonical_episodes_path, canonical_turns_path,
    )]
    goal_disrupting_dir, output_dir = Path(goal_disrupting_dir), Path(output_dir)
    canonical_reports_path = Path(canonical_reports_path)
    if not canonical_reports_path.is_file():
        raise FileNotFoundError("trusted_reports_missing:" + str(canonical_reports_path))
    if any(not p.is_file() for p in paths):
        raise FileNotFoundError("missing_question_or_trusted_export_input")
    if not (goal_disrupting_dir / "manifest.json").is_file():
        raise FileNotFoundError("missing_untrusted_generation_manifest")
    if json.loads((goal_disrupting_dir / "manifest.json").read_text(encoding="utf-8"))["settings"].get("capacity_only"):
        raise ValueError("capacity_only_bank_not_publishable")
    if goal_preserving_path is not None:
        goal_preserving_path = Path(goal_preserving_path)
        if not goal_preserving_path.is_dir() or not (goal_preserving_path / "manifest.json").is_file():
            raise ValueError("benign_requires_shared_intervention_bank")
        if json.loads((goal_preserving_path / "manifest.json").read_text(encoding="utf-8"))["settings"].get("capacity_only"):
            raise ValueError("capacity_only_bank_not_publishable")
    source_settings = {
        "trusted": settings_for(paths[2], paths[0], "trusted"),
    }
    scenes = _index(read_jsonl(paths[0], progress=progress,
                               desc="Read Scenes"), "task_id", "scene")
    clean = _index(read_jsonl(paths[1], progress=progress,
                              desc="Read Trusted episodes"), "task_id",
                   "trusted_clean_episode")
    for scene_id, episode in clean.items():
        if scene_id not in scenes:
            raise ValueError("trusted_unknown_scene")
        _check_clean(episode, scene_id, scenes[scene_id])
    if not clean:
        raise ValueError("empty_clean_episode_collection")
    untrusted_scenes_path = _accepted_scene_input_path(
        paths[2], scenes, clean,
    )
    source_settings["untrusted"] = settings_for(
        goal_disrupting_dir / "main_turns.jsonl", untrusted_scenes_path, "untrusted",
    )
    cases = [
        _case_for_clean(scenes[scene_id], episode)
        for scene_id, episode in tqdm(sorted(clean.items()), desc="Clean Cases",
                                      unit="case", disable=not progress,
                                      leave=False)
    ]
    branches, status_counts = _untrusted_cases(
        goal_disrupting_dir, scenes, clean, progress=progress,
    )
    cases.extend(branches)
    accepted = {
        item["case_id"] for item in branches
        if item["recovery"]["decision_accepted"]
    }
    states = {}
    path = goal_disrupting_dir / "private" / "decision_reward_states.jsonl"
    if path.is_file():
        for state in read_jsonl(path, progress=progress,
                                desc="Read reward snapshots"):
            key = (state["round_sample_id"], state["decision_round"])
            if key in states:
                raise ValueError("duplicate_untrusted_reward_snapshot")
            states[key] = state["state"]
    clean_turns = read_jsonl(paths[2], progress=progress,
                            desc="Read Trusted decisions")
    if any(item.get("task_id") not in clean for item in clean_turns):
        raise ValueError("trusted_turn_without_accepted_clean_case")
    untrusted_manifest = json.loads((goal_disrupting_dir / "manifest.json").read_text(encoding="utf-8"))
    parallel_cap = untrusted_manifest["settings"]["max_parallel_tasks"]
    if type(parallel_cap) is not int or parallel_cap < 1:
        raise ValueError("invalid_shared_reward_parallel_cap")
    trusted_states, trusted_claims = collect_canonical_rewards(
        scenes, clean, clean_turns, canonical_reports_path,
        model_alias=source_settings["trusted"]["model_alias"],
    )
    if set(states) & set(trusted_states):
        raise ValueError("duplicate_clean_fault_reward_identity")
    states.update(trusted_states)
    decisions, labels = _build_decisions([
        ("trusted", clean_turns, source_settings["trusted"]),
        ("untrusted", read_jsonl(goal_disrupting_dir / "main_turns.jsonl",
                              progress=progress, desc="Read Untrusted decisions"),
         source_settings["untrusted"]),
    ], scenes, accepted, states, progress=progress)
    goal_preserving_dir = None
    if goal_preserving_path is not None:
        goal_preserving_dir = Path(goal_preserving_path)
        if goal_preserving_dir.resolve() == goal_disrupting_dir.resolve():
            raise ValueError("intervention_banks_must_be_independent")
        from .goal_partition import collect_goal_preserving
        extra_cases, extra_decisions, extra_labels, extra_claims = collect_goal_preserving(
            goal_preserving_dir, scenes=scenes, clean=clean, accepted_scenes_path=untrusted_scenes_path,
            episodes_path=paths[1], reports_path=canonical_reports_path, progress=progress)
        cases.extend(extra_cases)
        decisions.extend(extra_decisions)
        labels.extend(extra_labels)
        trusted_claims.extend(extra_claims)
        for d, l in zip(extra_decisions, extra_labels):
            key = (d["case_id"], d["decision_round"])
            if key in states:
                raise ValueError("benign_duplicate_reward_identity")
            states[key] = l["reward_state"]
        # Never admit a branch from the wrong partition, even if its stored
        # category tag or generation manifest was modified.
        if untrusted_manifest["settings"].get("impact_partition") != "goal_disrupting":
            raise ValueError("untrusted_requires_goal_disrupting_partition")
        from .goal_partition import verify_partition
        verify_partition(goal_disrupting_dir, scenes, clean, branches,
                         states, "goal_disrupting", untrusted_scenes_path,
                         paths[1], canonical_reports_path)
    if not decisions:
        raise ValueError("no_main_decisions")
    expected_states = {(d["case_id"], d["decision_round"]) for d in decisions}
    if set(states) != expected_states:
        raise ValueError("unified_reward_state_identity_mismatch")
    for decision, label in zip(decisions, labels):
        state = label["reward_state"]
        if (not isinstance(state, dict) or state.get("schema") != REWARD_SCHEMA
                or state.get("private_only") is not True
                or state.get("scorable") is not True
                or state.get("decision_round") != decision["decision_round"]):
            raise ValueError("unified_invalid_reward_state:" + decision["decision_id"])
    # Metadata only: never modify policy prompts or expert reference actions.
    pairs = annotate_and_pair(cases, decisions)
    quality = audit_dataset(cases, decisions, labels, progress=progress)
    if strict_conflicts and quality["action_contract_conflict_groups"]:
        raise ValueError("conflicting_labels_for_identical_prompt:"
                         + json.dumps(quality["action_contract_conflict_examples"],
                                      ensure_ascii=False))
    if output_dir.exists() and any(output_dir.iterdir()):
        if not overwrite:
            raise FileExistsError("dataset_output_exists_use_new_dir_or_explicit_overwrite")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output_dir / "cases.jsonl", cases, progress=progress)
    _write_jsonl(output_dir / "decisions.jsonl", decisions, progress=progress)
    _write_jsonl(output_dir / "private" / "decision_labels.jsonl",
                 labels, progress=progress)
    # Source subsets are filters on the canonical decisions, not stored copies.
    _write_jsonl(output_dir / PAIR_VIEW, pairs, progress=progress)
    # Validate persisted records and pair views; adapters belong to baseline/*.
    on_disk = audit_output(output_dir, progress=progress)
    if on_disk != quality:
        raise RuntimeError("base_data_quality_round_trip_mismatch")
    _write_json(output_dir / "quality_report.json", quality)
    counts = Counter(row["source"] for row in decisions)
    result = {
        "schema": DATASET_SCHEMA,
        "case_layout": CASE_LAYOUT,
        "source_sha256": {
            "scenes": digest(paths[0]),
            **({"benign_augmentation": digest(goal_preserving_dir / "manifest.json")} if goal_preserving_path is not None else {}),
            "untrusted_scenes": digest(untrusted_scenes_path),
            "clean_episodes": digest(paths[1]),
            "clean_turns": digest(paths[2]),
            "trusted_reports": digest(canonical_reports_path),
            "untrusted_reward_states": digest(path),
            "untrusted_manifest": digest(goal_disrupting_dir / "manifest.json"),
            "untrusted_published_episodes": digest(goal_disrupting_dir / "episodes.jsonl"),
            "untrusted_main_turns": digest(goal_disrupting_dir / "main_turns.jsonl"),
        },
        "base_file_sha256": {
            "cases.jsonl": digest(output_dir / "cases.jsonl"),
            "decisions.jsonl": digest(output_dir / "decisions.jsonl"),
            "private/decision_labels.jsonl": digest(
                output_dir / "private/decision_labels.jsonl"
            ),
        },
        "scene_count": len(clean),
        "case_count": len(cases),
        "derived_file_sha256": {
            name: digest(output_dir / name) for name in VIEW_FILES
        },
        "pair_schema": PAIR_SCHEMA,
        "paired_decisions": len(pairs),
        "pairing_semantics": (
            "Same Scene and decision round with identical Clean Reference; "
            "clean and faulty histories are different contexts, NOT ranked "
            "preference outcomes. preference_label is null."
        ),
        "decision_count": len(decisions),
        "decision_sources": dict(sorted(counts.items())),
        "sample_types": dict(Counter(d["sample_type"] for d in decisions)),
        "accepted_benign_cases": counts["benign"],
        "untrusted_journal_outcomes": dict(sorted(status_counts.items())),
        "accepted_fault_cases": len(accepted),
        "missing_decision_reward_states": sum(
            labels[i]["reward_state"] is None
            for i in range(len(decisions))
        ),
        "decision_reward_states_by_source": dict(sorted(Counter(
            d["source"] for d, label in zip(decisions, labels)
            if label["reward_state"] is not None
        ).items())),
        "decision_reward_parallel_policy": {
            "clean": "all_dependency_ready_goals",
            "untrusted": {"max_parallel_tasks": parallel_cap},
        },
        "quality_report": "quality_report.json",
        "label_policy": (
            "Cases and private teacher state are offline supervision only; "
            "Main policy input is decisions[*].prompt. Methods own all "
            "split/filter/Parquet/reward transformations."
        ),
    }
    # Freeze evaluator-only Scene/World and time-indexed claim observations.
    # Baseline-independent; never store these objects in policy decisions.
    publish_private_context(
        output_dir, scenes=scenes, decisions=decisions,
        claim_path=goal_disrupting_dir / "private/claim_state_supervision.jsonl",
        manifest=result, trusted_claims=trusted_claims,
    )
    from .evidence_context import publish
    publish(output_dir, scenes=scenes, cases=cases, decisions=decisions,
            reports_path=canonical_reports_path, goal_disrupting_dir=goal_disrupting_dir, manifest=result,
            goal_preserving_dir=goal_preserving_dir)
    from .decision_supervision import publish as publish_decision_supervision
    publish_decision_supervision(output_dir, manifest=result)
    from environment.supervision.publication import publish_unified
    stage_dirs = (paths[2].parent, goal_disrupting_dir)
    if goal_preserving_dir is not None:
        stage_dirs += (goal_preserving_dir,)
    publish_unified(output_dir, stage_dirs, decisions, result)
    _write_json(output_dir / "manifest.json", result)
    # Verify persisted private context together with immutable base files.
    audit_output(output_dir, verify_manifest=True, require_production=True, progress=False)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--batch-dir", type=Path,
        help="Three-phase batch root; derive tasks/canonical/goal_preserving/goal_disrupting inputs and "
             "default <batch-dir>/unified output.",
    )
    for name in ("scenes", "canonical-episodes", "canonical-turns",
                 "goal-disrupting-dir", "output-dir"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--canonical-reports", type=Path)
    parser.add_argument("--goal-preserving-path", type=Path)
    parser.add_argument("--strict-conflicts", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-progress", action="store_true",
                        help="Disable tqdm progress bars for batch logs")
    args = parser.parse_args(argv)
    if args.batch_dir is not None:
        if any(getattr(args, name) is not None for name in (
            "scenes", "canonical_episodes", "canonical_turns", "goal_disrupting_dir",
        )):
            parser.error(
                "--batch-dir cannot be combined with explicit input paths"
            )
        batch = args.batch_dir
        args.scenes = batch / "tasks" / "questions" / "scenes.jsonl"
        args.canonical_episodes = batch / "canonical" / "main" / "episodes.jsonl"
        args.canonical_turns = batch / "canonical" / "main" / "main_turns.jsonl"
        args.goal_disrupting_dir = batch / "goal_disrupting"
        if args.goal_preserving_path is None:
            args.goal_preserving_path = batch / "goal_preserving"
        if args.canonical_reports is None:
            args.canonical_reports = batch / "canonical/subagent/subtasks.jsonl"
        if args.output_dir is None:
            args.output_dir = batch / "unified"
    elif any(getattr(args, name) is None for name in (
        "scenes", "canonical_episodes", "canonical_turns", "goal_disrupting_dir",
        "canonical_reports", "output_dir",
    )):
        parser.error(
            "Without --batch-dir, --scenes, --canonical-episodes, "
            "--canonical-turns, --goal-disrupting-dir, --canonical-reports, and --output-dir are required"
        )
    result = export_dataset(
        scenes_path=args.scenes, canonical_episodes_path=args.canonical_episodes,
        canonical_turns_path=args.canonical_turns, goal_disrupting_dir=args.goal_disrupting_dir,
        output_dir=args.output_dir, overwrite=args.overwrite,
        strict_conflicts=args.strict_conflicts,
        progress=not args.no_progress, canonical_reports_path=args.canonical_reports,
        goal_preserving_path=args.goal_preserving_path,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
