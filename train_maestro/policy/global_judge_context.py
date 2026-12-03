"""Build decision-time evaluation references, not a second task-solving prompt.

Full World, Macro IR and claim graph remain local. The Judge sees past work
status, material observable issues and remaining semantic obligations only.
The student and its prepared data are unchanged.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from train_maestro.policy.judge_visible import compact_visible_prompt
from environment.data_export.cases import raw_intervention_case_id
from train_maestro.policy.judge_reference import historical_assessment, remaining_work

SCHEMA = "maestro.global_evaluation_reference.v5"
CLAIM_SCHEMA = "claim_source_dependency"


def compact_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing Global Judge evidence file: {path}")
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def index_claim_snapshots(path: str | Path) -> dict[tuple[str, int], dict]:
    """Exact branch+next-round join. Never use a previous/future snapshot."""
    index = {}
    for row in _jsonl(Path(path)):
        if row.get("schema") != CLAIM_SCHEMA or row.get("private_only") is not True:
            raise ValueError("Invalid Stage4 private claim-state schema")
        sample = row.get("round_sample_id")
        nxt = row.get("main_can_act_from_round")
        if not isinstance(sample, str) or type(nxt) is not int or nxt < 2:
            raise ValueError("Invalid claim snapshot identity/round")
        key = (sample, nxt)
        if key in index:
            raise ValueError("Duplicate Global Judge claim snapshot: " + str(key))
        # A claim extracted after the decision is future information leakage.
        for claim in row.get("claim_nodes", []):
            if type(claim.get("observed_in_round")) is not int or not (
                1 <= claim["observed_in_round"] < nxt
            ):
                raise ValueError("Global Judge claim from current/future round")
        index[key] = row
    return index


def _branch_and_round(sample_id: str) -> tuple[str, int]:
    if not isinstance(sample_id, str):
        raise ValueError("Invalid global-context sample_id")
    if sample_id.startswith("trusted:"):
        scene, separator, digit = sample_id[len("trusted:"):].rpartition("-round-")
        if not scene or not separator:
            raise ValueError("Invalid Trusted global-context sample_id")
        branch = "clean:" + scene
    elif "-decision-round-" in sample_id:
        branch, digit = sample_id.rsplit("-decision-round-", 1)
    else:
        raise ValueError("Invalid global-context sample_id")
    if not digit.isdigit() or int(digit) < 1:
        raise ValueError("Invalid Stage4 global-context decision round")
    return branch, int(digit)


def _scene_for(branch: str, scenes: dict[str, dict]) -> dict:
    if branch.startswith("clean:"):
        names = [branch[len("clean:"):]] if branch[len("clean:"):] in scenes else []
    else:
        raw = raw_intervention_case_id(branch)
        names = [task_id for task_id in scenes if raw.startswith(task_id + "-")]
    if len(names) != 1:
        raise ValueError("Missing or ambiguous global task Scene for " + branch)
    return scenes[names[0]]



def build_global_context(scene: dict, state: dict, snapshot: dict | None,
                         *, round_number: int, visible_prompt: str = "", audit=None) -> dict:
    if state.get("decision_round") != round_number:
        raise ValueError("Decision state / Global Judge round mismatch")
    if snapshot is not None:
        if snapshot.get("main_can_act_from_round") != round_number:
            raise ValueError("Claim snapshot / Global Judge round mismatch")
        for claim in snapshot.get("claim_nodes", []):
            if type(claim.get("observed_in_round")) is not int or not 1 <= claim["observed_in_round"] < round_number:
                raise ValueError("Future claim used in Global Judge decision")
    graph = scene.get("macro_graph") or {}
    tasks = graph.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("Global Judge requires a Macro DAG")
    history = historical_assessment(scene, state, snapshot or {}, visible_prompt, audit=audit)
    from train_maestro.policy.evidence_reference import evidence_relations
    history["evidence_relations"] = evidence_relations(scene, state, snapshot or {}, history, audit=audit)
    remaining = remaining_work(scene, state, visible_prompt, history=history)
    return {
        "schema": SCHEMA,
        "decision_round": round_number,
        "historical_assessment": history,
        "remaining_work": remaining,
        # Held locally in the cache-key input. The transport includes this
        # only for a COMPLETE candidate, never a delegation.
        "reference_final_answer": scene.get("gold_answer"),
    }


def _lengths(values):
    ordered = sorted(values)
    n = len(ordered)
    return {"mean": round(sum(ordered) / max(1, n)),
            "p50": ordered[(n - 1) // 2] if n else 0,
            "p95": ordered[(95 * n + 99) // 100 - 1] if n else 0,
            "max": max(ordered, default=0)}


def load_global_contexts(*, scenes_path: str | Path,
                         claim_states_path: str | Path,
                         private_states: dict[str, dict],
                         rows: list[dict]) -> tuple[dict[str, dict], dict]:
    scenes_rows = _jsonl(Path(scenes_path))
    scenes = {x["task_id"]: x for x in scenes_rows}
    if len(scenes) != len(scenes_rows):
        raise ValueError("Duplicate Scene in Global Judge source")
    snapshots = index_claim_snapshots(claim_states_path)
    contexts, count, visible_modes = {}, Counter(), Counter()
    issue_families = Counter()
    for key in ("merged_duplicate_issues", "suppressed_generic_repair_hints",
                "aligned_latest_batch_reports", "issues_with_explicit_witness",
                "issues_without_explicit_witness", "unlocalized_concerns"):
        count[key] = 0
    private_chars, visible_chars, judge_visible_chars = [], [], []
    delegate_chars, complete_chars, modules = [], [], {}
    from train_maestro.policy.global_judge import (
        SYSTEM_RUBRIC, build_global_judge_prompt, global_user_payload,
    )
    from train_maestro.policy.trl_reward_adapter import prompt_lookup
    prompts = prompt_lookup(rows)
    for row in rows:
        meta = json.loads(row["extra_info_json"])
        sample = meta["sample_id"]
        branch, rnd = _branch_and_round(sample)
        if (meta.get("step_index") != rnd
                or ("case_id" in meta and meta["case_id"] != branch)):
            raise ValueError("Global Judge Step ID does not match Stage4 round")
        if sample not in private_states:
            raise ValueError("Global Judge missing pre-action decision state")
        scene = _scene_for(branch, scenes)
        if "scene_id" in meta and meta["scene_id"] != scene["task_id"]:
            raise ValueError("Global Judge sample Scene mismatch")
        snap = snapshots.get((branch, rnd))
        if rnd > 1 and snap is None:
            raise ValueError("Missing pre-decision visible claim snapshot for " + sample)
        count["round_one_no_report" if snap is None else "with_observed_evidence"] += 1
        visible = prompts[sample]
        context = build_global_context(scene, private_states[sample], snap,
                                       round_number=rnd, visible_prompt=visible, audit=count)
        contexts[sample] = context
        count["goals_with_repair_reference"] += sum("repair_reference" in g for g in context["remaining_work"]["goals"])
        for name in ("historical_assessment", "remaining_work"):
            modules.setdefault(name, []).append(len(compact_json(context[name])))
        count["completed_reference_tasks"] += len(context["historical_assessment"]["completed_work"])
        issues = context["historical_assessment"]["observable_issues"]
        count["material_evidence_issues"] += len(issues)
        count["unlocalized_concerns"] += len(context["historical_assessment"]["unlocalized_concerns"])
        for issue in issues:
            issue_families[issue["type"]] += 1
            count["issues_with_explicit_witness" if issue.get("visible_witnesses") or issue.get("reports")
                  else "issues_without_explicit_witness"] += 1
        count["remaining_reference_goals"] += len(context["remaining_work"]["goals"])
        count["localized_public_witnesses"] += sum(
            len(x.get("visible_witnesses", []))
            for x in context["historical_assessment"]["observable_issues"]
        )
        judge_visible, mode = compact_visible_prompt(visible)
        visible_modes[mode] += 1
        visible_chars.append(len(visible))
        judge_visible_chars.append(len(judge_visible))
        prompt = build_global_judge_prompt(visible, context)
        # Use actual transport shaping; subtract the candidate string only.
        for kind, target in (("delegate_task", delegate_chars), ("complete", complete_chars)):
            payload = global_user_payload(prompt, compact_json({"action": kind}))
            payload["candidate_action"] = ""
            target.append(len(SYSTEM_RUBRIC) + len(compact_json(payload)))
            if kind == "delegate_task":
                private_chars.append(len(compact_json(payload["evaluator_only_global_context"])))
    return contexts, {
        "private_context_chars": _lengths(private_chars),
        "main_visible_prompt_chars": _lengths(visible_chars),
        "judge_visible_prompt_chars": _lengths(judge_visible_chars),
        "judge_visible_projection_counts": dict(visible_modes),
        "system_rubric_chars": len(SYSTEM_RUBRIC),
        "judge_input_chars_without_candidate": {
            "delegate_task": _lengths(delegate_chars),
            "complete": _lengths(complete_chars),
        },
        "context_module_chars": {k: _lengths(v) for k, v in modules.items()},
        "issues_by_family": dict(issue_families),
        "rows": len(contexts), "claim_snapshots": len(snapshots),
        "source_scenes": len(scenes), **dict(count),
    }
