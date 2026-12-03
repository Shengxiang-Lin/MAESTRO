"""Plan and select real feedback windows from canonical trajectories.

Offline selection can use the frozen task graph. It must never modify a
trusted prefix, create a new verifier, or expose future evidence to Main.
"""
from __future__ import annotations

import random

from .scenario_generator import make_scenario


def select_feedback_rounds(
    rounds: list[tuple[int, dict]], *,
    limit: int | None, strategy: str, seed: int,
    scene: dict | None = None,
) -> list[tuple[int, dict]]:
    """Cover chronological positions, optionally favoring evidence-rich ones.

    `evidence_aware` preserves the same early/middle/late buckets as
    `stratified`, but selects the strongest frozen source/verification
    affordance in each bucket. This is sampling metadata, not a Main action
    or evidence presented to Main. Unknown structural claims score zero.
    """
    if strategy not in {"chronological", "stratified", "evidence_aware"}:
        raise ValueError("invalid_feedback_round_sampling_strategy")
    if limit is not None and (
        type(limit) is not int or limit < 1
    ):
        raise ValueError("invalid_feedback_round_sampling_limit")
    if strategy == "evidence_aware" and scene is None:
        raise ValueError("evidence_aware_sampling_requires_scene")
    if limit is None or limit >= len(rounds):
        return list(rounds)
    if strategy == "chronological":
        return list(rounds[:limit])

    rng = random.Random(seed)
    graph = (scene or {}).get("macro_graph", {})
    tasks = {task["task_id"]: task for task in graph.get("tasks", [])}
    waves = graph.get("reference_waves", [])

    def score(decision_round: int) -> tuple[int, int, int]:
        wave_index = decision_round - 2
        if not 0 <= wave_index < len(waves):
            return (0, 0, 0)
        incoming = waves[wave_index]
        joined = sum(
            bool(task.get("source_ids"))
            and any(step.get("op") == "join"
                    for step in task.get("operator_chain", []))
            for tid in incoming if (task := tasks.get(tid))
        )
        multi = sum(
            len(tasks[tid].get("source_ids", [])) > 1
            for tid in incoming if tid in tasks
        )
        verify = sum(
            tasks[tid].get("macro_role") == "verification"
            for tid in incoming if tid in tasks
        )
        consumers = sum(
            bool(set(task.get("depends_on", [])) & set(incoming))
            for task in tasks.values()
        )
        # Verification and multi-source join gates are not proof of
        # corroboration. They are simply more informative fork sites.
        return (verify * 5 + joined * 3 + multi * 2,
                consumers, len(incoming))

    selected = []
    for bucket in range(limit):
        choices = rounds[(bucket * len(rounds)) // limit:
                         ((bucket + 1) * len(rounds)) // limit]
        if strategy == "stratified":
            selected.append(rng.choice(choices))
        else:
            # Stable tie-breaking varies selected sites across questions
            # with the same graph motif, but never uses future Gold rows.
            order = list(choices)
            rng.shuffle(order)
            selected.append(max(order, key=lambda row: score(row[0])))
    return sorted(selected, key=lambda item: item[0])


def plan_feedback_rounds(
    scenes: list[dict], base: dict[str, dict], *,
    branches_per_scene: int | None = None, seed: int = 17,
    round_sampling_strategy: str = "chronological",
) -> tuple[list[dict], int, int]:
    """Extract genuine returned Trusted batches without selecting old faults."""
    if branches_per_scene is not None and (
        type(branches_per_scene) is not int or branches_per_scene < 1
    ):
        raise ValueError("invalid_debug_round_cap")
    planned, no_base, no_rounds = [], 0, 0
    for scene_index, scene in enumerate(scenes):
        episode = base.get(scene["task_id"])
        if episode is None:
            no_base += 1
            continue
        delegates = [
            row for row in episode["trajectory"]
            if row["action"] == "delegate_task"
        ]
        waves = scene["macro_graph"]["reference_waves"]
        if len(delegates) > len(waves):
            raise ValueError("trusted_delegate_exceeds_reference_waves")
        rounds = []
        for index, delegate in enumerate(delegates):
            if delegate.get("attempt") != index + 1:
                raise ValueError("trusted_delegate_round_alignment_invalid")
            results = (delegate.get("result") or {}).get("subtask_results")
            if not isinstance(results, list) or len(results) != len(waves[index]):
                raise ValueError("trusted_returned_batch_alignment_invalid")
            rounds.append((index + 2, delegate))
        rounds = select_feedback_rounds(
            rounds, limit=branches_per_scene,
            strategy=round_sampling_strategy,
            seed=seed + scene_index * 1009, scene=scene,
        )
        if not rounds:
            no_rounds += 1
        for decision_round, previous_delegate in rounds:
            plan = {
                "index": len(planned),
                "unit": "main_feedback_round",
                "sample_id": (
                    scene["task_id"] + f"-fork-round-{decision_round:02d}"
                ),
                "scene_index": scene_index,
                "task_id": scene["task_id"],
                "branch_round": decision_round,
                "received_from_delegate_round": decision_round - 1,
                "incoming_task_ids": list(waves[decision_round - 2]),
                "incoming_subtask_count": len(
                    previous_delegate["result"]["subtask_results"]
                ),
                "fault_mode": None,
                "faults": [],
                "skip_reason": None,
            }
            plan["scenario_plan"] = make_scenario(scene, plan)
            planned.append(plan)
    return planned, no_base, no_rounds
