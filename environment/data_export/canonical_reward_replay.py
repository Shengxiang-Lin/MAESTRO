"""Replay current typed canonical histories for the shared private decision reward.

No LLM call, new trajectory, or future report is needed. The reviewed
WorkProducts validate the clean reference; only completed prefix batches
enter the live execution state. All ready alternatives, not just the
frozen teacher wave, contribute to the reward contract.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

from environment.trajectory_synthesis.main.prompt_renderer import o1_history, source_catalog
from environment.trajectory_synthesis.main.trajectory_builder import (
    _strict_reports, _history_item, _main_report, _answer_text,
    clean_reference_identity,
)
from environment.trajectory_synthesis.subagent.public_surface import reviewed_public_view
from environment.evidence_intervention.state_machine import ExecutionState
from environment.evidence_semantics.policy import SEMANTICS_VERSION
from environment.evidence_semantics.decision import (
    analyze_decision, canonical_dispatch_issue, capture_context,
)
from environment.evidence_semantics.support import validate_public_goal
from environment.evidence_intervention.inspection.visible_claim_state import audit_visible_claim_states



def replay_canonical_decisions(scene, episode, turns, reports, *, model_alias):
    """Return private pre-action reward states and claim snapshots for one Scene."""
    sid = scene["task_id"]
    case = "clean:" + sid
    if (episode.get("evidence_semantics_version") != SEMANTICS_VERSION
            or episode.get("public_goal_resolution") is not True
            or not scene.get("problem_spec", {}).get("macro_plan", {}).get("goal_spec")):
        raise ValueError("trusted_reward_current_typed_goal_required:" + sid)
    reviewed = {
        tid: reviewed_public_view(row)
        for tid, row in _strict_reports(scene, reports).items()
    }
    if (episode.get("task_id") != sid
            or episode.get("trusted_subagent_feedback") is not True
            or episode.get("clean_reference_id") !=
            clean_reference_identity(scene, reviewed)["clean_reference_id"]):
        raise ValueError("trusted_reward_clean_reference_mismatch:" + sid)
    graph = scene["macro_graph"]
    waves = graph["reference_waves"]
    state = ExecutionState(scene, reviewed)
    catalog = source_catalog(scene)
    entries, bindings = [], {}
    steps = episode["trajectory"]
    ordered = {t["round"]: t for t in turns}
    if len(ordered) != len(turns) or set(ordered) != set(range(1, len(steps) + 1)):
        raise ValueError("trusted_reward_turn_coverage_mismatch:" + sid)
    if not steps or steps[-1]["action"] != "complete":
        raise ValueError("trusted_reward_missing_completion:" + sid)
    states = {}
    for rnd, step in enumerate(steps, 1):
        turn = ordered[rnd]
        action = {k: step[k] for k in ("action", "reasoning", "params")}
        if (step["attempt"] != rnd or turn["task_id"] != sid
                or turn["output"] != action
                or turn["input"] != {"subtask_history": o1_history(entries)}):
            raise ValueError("trusted_reward_history_mismatch:" + sid)
        context = analyze_decision(state, max_retries=0)
        if context.repairs:
            raise ValueError("trusted_reward_has_public_anomaly:" + sid)
        ready = context.ready
        can_complete = context.completion is not None
        if can_complete and context.completion.get("expected") is not None:
            if not validate_public_goal(scene, context.completion):
                raise ValueError("trusted_reward_public_goal_replay_mismatch:" + sid)
        max_parallel_tasks = max(1, len(ready))
        snapshot = capture_context(
            state, context, round_number=rnd, max_parallel_tasks=max_parallel_tasks,
            catalog=catalog, model_alias=model_alias)
        if not snapshot["scorable"]:
            raise ValueError("trusted_reward_unscorable:" + sid)
        states[(case, rnd)] = snapshot
        if action["action"] == "complete":
            if (rnd != len(steps) or not can_complete
                    or action["params"]["answer"] != _answer_text(scene)):
                raise ValueError("trusted_reward_invalid_completion:" + sid)
            continue
        if action["action"] != "delegate_task" or can_complete or rnd > len(waves):
            raise ValueError("trusted_reward_invalid_dispatch:" + sid)
        wave = waves[rnd - 1]
        issue = canonical_dispatch_issue(context, wave)
        if issue is not None:
            raise ValueError(f"trusted_reward_illegal_teacher_wave:{sid}:round={rnd}:{issue}")
        assignments = action["params"]["tasks"]
        returned = step["result"]["subtask_results"]
        if (not wave or len(wave) > max_parallel_tasks or len(set(wave)) != len(wave)
                or not set(wave) <= {x["task_id"] for x in snapshot["actionable"]}
                or len(wave) != len(assignments) or len(wave) != len(returned)):
            raise ValueError(
                f"trusted_reward_illegal_teacher_wave:{sid}:round={rnd}:"
                f"wave={wave}:ready={ready}:cap={max_parallel_tasks}"
            )
        bindings[rnd] = wave
        # Capture t first, then replay the actual t-th returned batch.
        for slot, (tid, assignment, report) in enumerate(zip(wave, assignments, returned)):
            if report != _main_report(reviewed[tid], assignment, slot,
                                      model_alias=model_alias):
                raise ValueError("trusted_reward_report_mismatch:" + tid)
            attempt = state.register(tid)
            if attempt.status != "done" or attempt.product is None:
                raise ValueError("trusted_reward_clean_execution_mismatch:" + tid)
            state.set_public_report(tid, report, round_number=rnd)
        entries.append({
            "attempt": rnd, "is_parallel_batch": True,
            "subtask_results": [_history_item(report) for report in returned],
            "total_cost": 0.0, "total_steps": step["result"]["total_steps"],
        })
    audit = audit_visible_claim_states(
        scene, [s for s in steps if s["action"] == "delegate_task"],
        task_ids_by_round=bindings,
    )
    claims = [{
        "round_sample_id": case, "task_id": sid,
        "main_can_act_from_round": snap["main_can_act_from_round"],
        "schema": audit["schema"], "schema_version": audit["schema_version"],
        **{key: snap[key] for key in (
            "claim_nodes", "claim_states", "claim_relations",
            "claim_dependency_edges", "task_dependency_edges",
        )},
        "report_events": snap["returned_source_reports"],
        "transitions": snap["state_changes"],
        "source": "main_visible_received_reports_only", "private_only": True,
    } for snap in audit["rounds"]]
    if {row["main_can_act_from_round"] for row in claims} != set(range(2, len(steps) + 1)):
        raise ValueError("trusted_reward_claim_round_coverage:" + sid)
    return states, claims


def collect_canonical_rewards(scenes, episodes, turns, reports_path: Path, *,
                            model_alias: str):
    """Replay existing artifacts; preserve their public bytes and identities."""
    reports, by_scene = defaultdict(list), defaultdict(list)
    with Path(reports_path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if row["scene_task_id"] in episodes:
                    reports[row["scene_task_id"]].append(row)
    for turn in turns:
        by_scene[turn["task_id"]].append(turn)
    states, claims = {}, []
    for sid, episode in episodes.items():
        current, visible = replay_canonical_decisions(
            scenes[sid], episode, by_scene[sid], reports[sid],
            model_alias=model_alias,
        )
        states.update(current)
        claims.extend(visible)
    return states, claims
