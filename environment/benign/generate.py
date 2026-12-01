"""Bounded benign variants of canonical accepted decision prefixes.

The canonical clean reference is the anchor for both Trusted augmentation
and Untrusted fault pairs. A variant is a single new decision, NOT a full
clean episode or a replacement clean reference. The current implementation
changes one optional cited event assertion in the newest returned batch.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path
import random
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

from environment.persistence import read_jsonl, write_json_atomic, file_digest
from environment.data_export.trusted_reward_replay import replay_trusted_decisions
from environment.supervision.thinking import construct
from environment.trusted.main.action_author import (
    author_delegate_action, action_issues, trusted_main_reasoning_issues,
)
from environment.trusted.main.action_assignment import _assignment
from environment.trusted.main.prompt_renderer import o1_history, o1_prompt, source_catalog
from environment.trusted.main.reasoning_fidelity import (
    build_round_evidence_contract, check_reasoning_fidelity,
)
from environment.trusted.main.trajectory_builder import _hash, _history_item
from environment.trusted.subagent.realize import realize_scene
from environment.untrusted.inspection.visible_claim_state import audit_visible_claim_states
from environment.untrusted.inspection.publication_guard import review_turn_surface
from environment.untrusted.orchestration.action_binding import bind_tasks
from environment.untrusted.rewards.decision_reward_state import capture_decision_state
from environment.untrusted.state_machine import ExecutionState
from .atomic_evidence import event_interventions, apply_intervention


def _received(scene, prefix):
    state = ExecutionState(scene, {})
    entries, bindings = [], {}
    for step in prefix:
        rnd = step["attempt"]
        wave = scene["macro_graph"]["reference_waves"][rnd - 1]
        reports = step["result"]["subtask_results"]
        if len(wave) != len(reports):
            raise ValueError("benign_prefix_cardinality")
        bindings[rnd] = wave
        for tid, report in zip(wave, reports):
            attempt = state.register(tid)
            if attempt.status != "done":
                raise ValueError("benign_prefix_execution_not_done")
            state.set_public_report(tid, report, round_number=rnd)
        entries.append({"attempt": rnd, "is_parallel_batch": True,
                        "subtask_results": [_history_item(r) for r in reports],
                        "total_cost": 0.0, "total_steps": step["result"]["total_steps"]})
    return state, entries, bindings


def enumerate_candidates(scene, episode, reports, turns, *, model_alias):
    """Return atomic intervention descriptors and verified canonical states."""
    states, _ = replay_trusted_decisions(scene, episode, turns, reports,
                                        model_alias=model_alias)
    oracle = {r["macro_task_id"]: r for r in realize_scene(scene)["macro_tasks"]}
    steps = episode["trajectory"]
    previous = {}
    candidates = []
    for step, nxt in zip(steps, steps[1:]):
        rnd = step["attempt"]
        wave = scene["macro_graph"]["reference_waves"][rnd - 1]
        returned = step["result"]["subtask_results"]
        # Initial slice deliberately excludes terminal completion variants.
        if nxt["action"] == "delegate_task":
            tasks = {t["task_id"]: t for t in scene["macro_graph"]["tasks"]}
            for slot, (tid, report) in enumerate(zip(wave, returned)):
                for op in event_interventions(scene, tasks[tid], oracle[tid], report, previous):
                    candidates.append({"round": rnd + 1, "slot": slot,
                                       "task_id": tid, "intervention": op})
        previous.update(zip(wave, returned))
    return candidates, states


def review_candidate(scene, episode, reports, turns, candidate, *,
                     model_alias, sub_model, max_attempts, report_critic,
                     author, critic, max_revisions=2, recorded=None):
    """Recompute the actual visible decision state before reviewing the action."""
    if recorded is None and not all((report_critic, author, critic)):
        raise ValueError("benign_requires_review_clients")
    descriptors, baseline_states = enumerate_candidates(
        scene, episode, reports, turns, model_alias=model_alias)
    if candidate not in descriptors:
        raise ValueError("benign_candidate_not_enumerated")
    rnd = candidate["round"]
    sid = scene["task_id"]
    ref = episode["clean_reference_id"]
    cid = "benign:" + _hash([ref, candidate])[:24]
    did = cid + f":round:{rnd:02d}"
    base = {"schema": "maestro.benign_atomic_candidate", "private_only": True,
            "scene_id": sid, "clean_reference_id": ref, "parent_case_id": "clean:" + sid,
            "decision_round": rnd, "decision_id": did,
            "intervention": candidate,
            "release_policy": "requires_export_replay"}
    def reject(reason, **extra):
        return {**base, "status": "rejected", "reason": reason, **extra}
    prefix = deepcopy(episode["trajectory"][:rnd - 1])
    prior, _, _ = _received(scene, prefix[:-1])
    tid, slot = candidate["task_id"], candidate["slot"]
    task = prior.tasks[tid]
    oracle = next(r for r in realize_scene(scene)["macro_tasks"] if r["macro_task_id"] == tid)
    original = prefix[-1]["result"]["subtask_results"][slot]
    try:
        modified = apply_intervention(scene, task, oracle, original,
                                      prior.public_reports, candidate["intervention"])
    except ValueError as exc:
        return reject(str(exc))
    prefix[-1]["result"]["subtask_results"][slot] = modified
    state, entries, bindings = _received(scene, prefix)
    state.cross_source_checks_enabled = True
    schedule = state.scheduling_state()
    if schedule["repair"] or state.active_public_conflicts():
        return reject("benign_visible_discrepancy")
    baseline = baseline_states[("clean:" + sid, rnd)]
    reward = capture_decision_state(
        state, round_number=rnd, repairs=[], ready=schedule["ready"],
        blocked=schedule["blocked"], max_parallel_tasks=baseline["max_parallel_tasks"],
        catalog=source_catalog(scene), model_alias=model_alias, event_pending=False,
        can_complete=False)
    # Conservative exact legal-state equivalence: do not force unchanged
    # action labels onto an altered required field, key, or task scope.
    if not reward["scorable"] or reward != baseline:
        return reject("benign_decision_contract_changed")
    audit = audit_visible_claim_states(scene, prefix, task_ids_by_round=bindings)
    snap = audit["rounds"][-1]
    claims = {"task_id": sid, "round_sample_id": cid,
              "main_can_act_from_round": rnd, "schema": audit["schema"],
              "schema_version": audit["schema_version"],
              **{k: snap[k] for k in ("claim_nodes", "claim_states", "claim_relations",
                  "claim_dependency_edges", "task_dependency_edges")},
              "report_events": snap["returned_source_reports"], "transitions": snap["state_changes"],
              "source": "main_visible_received_reports_only", "private_only": True}
    if any(v["status"] in {"disputed", "intra_report_conflict"}
           for v in claims["claim_states"].values()):
        return reject("benign_claim_conflict")
    # The deterministic editor is the report author. Review the exact
    # changed public report, not a paraphrase which could add extra edits.
    if recorded is not None:
        review = recorded["report_review"]
    else:
        try:
            review = report_critic.complete_json(
                "You review a truthful, single-assertion change to a completed evidence report. "
                "Reject any altered required result, unsupported fact, source attribution, "
                "misleading omission, or unnatural delivery. Return JSON with verdict "
                "(pass/fail), grounded, answer_scope_preserved, evidence_scope_respected, "
                "natural (each a boolean).",
                json.dumps({"question": scene["question"], "original": original,
                            "candidate": modified, "authorized_atom": candidate["intervention"],
                            "required_fields": task["outputs"]["typed_relation"],
                            "prior_received_reports": list(prior.public_reports.values())},
                           ensure_ascii=False))
        except Exception as exc:
            return reject("benign_report_review_backend:" + str(exc)[:150])
    axes = ("grounded", "answer_scope_preserved", "evidence_scope_respected", "natural")
    if not isinstance(review, dict) or review.get("verdict") != "pass" or not all(
            review.get(k) is True for k in axes):
        return reject("benign_report_review_failed", report_review=review)

    wave = scene["macro_graph"]["reference_waves"][rnd - 1]
    catalog = source_catalog(scene)
    # The canonical assignment builder consumes reviewed records, not
    # the flattened Main-facing report. Reuse those records with only
    # the intervened Finish Result replaced.
    from environment.trusted.subagent.public_surface import reviewed_public_view
    delivered = {r["macro_task_id"]: reviewed_public_view(r) for r in reports
                 if r["macro_task_id"] in state.public_reports}
    delivered[tid]["finish_result"] = deepcopy(modified["finish_result"])
    assignments = [_assignment(state.tasks[t], catalog, delivered,
                               model_alias=model_alias, compile_contract=True) for t in wave]
    prompt = o1_prompt(scene, entries, attempt=rnd, max_attempts=max_attempts,
                       sub_model=sub_model, model_alias=model_alias)
    history = o1_history(entries)
    contract = build_round_evidence_contract(
        assignments, delivered, has_later_delegation=rnd < len(episode["trajectory"]) - 1)
    def guard(reason):
        return (trusted_main_reasoning_issues(reason, delivered)
                + check_reasoning_fidelity(reason, contract))
    if recorded is not None:
        action, status = recorded["decision"]["reference_action"], recorded["main_review"]
    else:
        action, status = author_delegate_action(
            assignments=assignments, prompt=prompt, author=author, critic=critic,
            max_revisions=max_revisions, freeze_assignment_prose=True,
            trusted_reasoning_only=True, round_evidence_contract=contract,
            reasoning_guard=guard)
    if (action is None or status.get("status") != "accepted"
            or not status.get("mode", "").startswith("llm_reviewed_")
            or action_issues(action, assignments, prompt=prompt)
            or guard(action["reasoning"])):
        return reject("benign_main_not_reviewed", report_review=review, main_review=status)
    bound = bind_tasks(action["params"]["tasks"], reward)
    if (not bound["valid"] or bound["task_ids"] != wave
            or review_turn_surface({"input": {"subtask_history": history}, "output": action})):
        return reject("benign_main_binding_failed", report_review=review, main_review=status)
    from environment.supervision.decisions import DECISION_SCHEMA, LABEL_SCHEMA
    from environment.trusted.main.trajectory_builder import _answer_text
    row = {"schema": DECISION_SCHEMA, "decision_id": did, "scene_id": sid,
           "case_id": cid, "source": "benign", "decision_round": rnd,
           "generation_mode": status["mode"], "question": scene["question"],
           "visible_state": {"subtask_history": history},
           "prompt": [{"role": "user", "content": prompt}], "reference_action": action}
    label = {"schema": LABEL_SCHEMA,
             **{k: deepcopy(row[k]) for k in ("decision_id", "scene_id", "case_id", "reference_action")},
             "ground_truth": _answer_text(scene), "reward_state": reward}
    thinking = construct({**row, "state_type": "benign_decision",
                          "eligible_by_deterministic_checks": True},
                         label, claims, scene=scene)
    if thinking["status"] != "constructed":
        return reject("benign_thinking_requires_review", report_review=review, main_review=status)
    result = {**base, "status": "reviewed", "decision_effect": "invariance_verified",
            "group_id": _hash([ref, rnd, episode["trajectory"][:rnd - 1]]),
            "decision": row, "label": label, "claim_snapshot": claims,
            "thinking": thinking, "report_review": review, "main_review": status,
            "received_prefix": prefix}
    if recorded is not None and result != recorded:
        raise ValueError("benign_recorded_candidate_replay_mismatch:" + did)
    return result


def generate_benign(canonical_dir, *, output_dir, target, model_alias, sub_model,
                          max_attempts, report_critic, author, critic,
                          max_revisions=2, seed=17, workers=16):
    """Bounded opt-in candidate review; no canonical files are rewritten."""
    root = Path(canonical_dir).resolve()
    if type(target) is not int or target < 1:
        raise ValueError("benign_target_must_be_positive")
    output_dir = Path(output_dir).resolve()
    if output_dir == root or root in output_dir.parents or output_dir in root.parents:
        raise ValueError("benign_output_overlaps_canonical")
    output = output_dir / "augmentation.json"
    if output.exists():
        raise FileExistsError(output)
    paths = {"scenes": root / "main/accepted_scenes.jsonl",
             "episodes": root / "main/episodes.jsonl",
             "turns": root / "main/main_turns.jsonl",
             "reports": root / "subagent/subtasks.jsonl"}
    hashes = {k: file_digest(p) for k,p in paths.items()}
    scenes = {s["task_id"]: s for s in read_jsonl(paths["scenes"])}
    episodes = {e["task_id"]: e for e in read_jsonl(paths["episodes"])}
    reports, turns = defaultdict(list), defaultdict(list)
    for row in read_jsonl(paths["reports"]):
        reports[row["scene_task_id"]].append(row)
    for row in read_jsonl(paths["turns"]):
        turns[row["task_id"]].append(row)
    available = defaultdict(list)
    for sid, scene in scenes.items():
        candidates, _ = enumerate_candidates(scene, episodes[sid], reports[sid], turns[sid],
                                             model_alias=model_alias)
        for c in candidates:
            available[c["intervention"]["operation"]].append((sid, c))
    rng = random.Random(seed)
    for group in available.values():
        rng.shuffle(group)
    pool = []
    while any(available.values()):
        for key in sorted(available):
            if available[key]:
                pool.append(available[key].pop())
    counts = Counter(c["intervention"]["operation"] for _, c in pool)
    # Cap reviewed attempts (not guaranteed positive yield).
    if type(workers) is not int or not 1 <= workers <= 64:
        raise ValueError("benign_invalid_workers")
    def review(item):
        sid, candidate = item
        return review_candidate(
            scenes[sid], episodes[sid], reports[sid], turns[sid], candidate,
            model_alias=model_alias, sub_model=sub_model, max_attempts=max_attempts,
            report_critic=report_critic, author=author, critic=critic,
            max_revisions=max_revisions)
    selected = pool[:target]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        records = list(tqdm(executor.map(review, selected), total=len(selected),
                            desc="Benign evidence interventions", unit="decision"))
    if {k: file_digest(p) for k,p in paths.items()} != hashes:
        raise ValueError("benign_canonical_inputs_changed")
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {"target_review_attempts": target, "available_by_operation": dict(counts),
               "reviewed_attempts": len(records),
               "accepted": sum(r["status"] == "reviewed" for r in records),
               "rejected_by_reason": dict(Counter(r["reason"] for r in records if r["status"] == "rejected")),
               "accepted_by_operation": dict(Counter(r["intervention"]["intervention"]["operation"]
                                            for r in records if r["status"] == "reviewed"))}
    write_json_atomic(output, {"schema": "maestro.benign_atomic_augmentation",
        "private_only": True, "input_sha256": hashes, "summary": summary,
        "constructor_source_sha256": __import__("environment.supervision.publication", fromlist=["constructor_source_hashes"]).constructor_source_hashes(),
        "candidates": records}, trailing_newline=True)
    return {**summary, "status": "done" if summary["accepted"] else "partial", "output": str(output)}
