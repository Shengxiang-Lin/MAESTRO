"""Explicit, replay-validated recovery augmentation for orchestration SFT.

The canonical Unified cases and same-round pairs remain immutable. A
continuation inherits its original Scene split; no recovery example is
used to resplit the corpus. The input review audit is private, not a
policy input, and replay performs no model calls.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

from environment.persistence import file_digest, read_jsonl
from environment.data_export.source_io import settings_for
from environment.supervision.thinking.constructor import construct
from environment.trajectory_synthesis.main.prompt_renderer import o1_history, o1_prompt
from environment.trajectory_synthesis.main.action.assignment import proposed_template_action
from environment.trajectory_synthesis.main.action.validation import completion_issues
from environment.evidence_intervention.decision_reward_replay import replay_decision_context
from environment.evidence_intervention.inspection.visible_claim_state import audit_visible_claim_states
from environment.schema import decision_claim_snapshots
from environment.evidence_intervention.inspection.publication_guard import review_turn_surface
from environment.evidence_intervention.orchestration.action_binding import bind_tasks
from environment.evidence_intervention.recovery_continuation import execute_received_batch, alternative_recheck_batches
from environment.evidence_intervention.recovery_review import validate_recovery_delivery
from environment.evidence_intervention.runtime.evidence_planning import plan_evidence_batch
from environment.evidence_intervention.trajectory_builder import source_catalog, _history_batch
from train_maestro.data.contracts import REVIEWED_MODES


def _require(condition, reason):
    if not condition:
        raise ValueError("recovery_sft:" + reason)


def _action(step):
    return {key: deepcopy(step[key]) for key in ("action", "reasoning", "params")}


def validate_candidate(candidate, scene, parent, journal, parent_label, rendering, limits, *,
                       project_completion_reasoning=False):
    """Re-execute the exact reviewed branch, and recompute reward and Thinking."""
    from train_maestro.evidence.data import action_valid, safe_target, action_text, SCHEMA, project_action
    cid, sid = parent["case_id"], scene["task_id"]
    ep, audit = journal["episode"], journal["private_audit"]
    _require(journal["status"] == "single_turn_accepted"
             and journal["round_sample_id"] == cid
             and ep == parent["intervention"]["episode"]
             and parent["recovery"]["decision_accepted"] is True,
             "parent_journal_mismatch")
    rnd = ep["branch_round"]
    branch = candidate["branch"]
    new_case = cid + ":recovery:" + branch
    did = new_case + f":round:{rnd + 1:02d}"
    row, label = candidate["decision"], candidate["label"]
    _require(candidate.get("schema") == "maestro.reviewed_recovery_candidate"
             and candidate.get("private_only") is True
             and candidate.get("release_policy") == "reviewed_candidate_not_auto_promoted"
             and candidate["parent_case_id"] == cid and candidate["scene_id"] == sid
             and candidate["decision_round"] == rnd + 1
             and candidate["decision_id"] == did
             and row["decision_id"] == did and row["case_id"] == new_case
             and row["scene_id"] == sid and row["decision_round"] == rnd + 1
             and row["source"] == "goal_disrupting" and row["state_type"] == "recovery_continuation"
             and row.get("eligible_by_deterministic_checks") is True,
             "candidate_identity_mismatch")
    settings = audit["decision_reward_settings"]
    _require(settings["model_alias"] == rendering["model_alias"]
             and rnd < limits["max_rounds"] == rendering["max_attempts"],
             "prompt_settings_mismatch")
    state, snapshot = replay_decision_context(scene, ep, audit, **settings)
    _require(snapshot == parent_label["reward_state"] and snapshot["scorable"]
             and ep["trajectory"][-1]["action"] == "delegate_task", "parent_reward_mismatch")
    last = ep["trajectory"][-1]
    chosen = audit["decision_audit"][0]["task_ids"]
    binding = bind_tasks(last["params"]["tasks"], snapshot)
    _require(binding["valid"] and binding["task_ids"] == chosen
             and any(opt["kind"] == "repair" for opt in binding["selected"]),
             "parent_recovery_binding")
    dispatched = _action(last)
    failed = None
    if branch == "missing_retry":
        failed = next(tid for tid in chosen if any(
            o["task_id"] == tid and o["kind"] == "repair" for o in snapshot["actionable"]))
    elif branch.startswith("alternate_recheck_"):
        alternatives = alternative_recheck_batches(state, snapshot, chosen)
        i = int(branch.rsplit("_", 1)[1]) - 1
        _require(0 <= i < len(alternatives), "invalid_alternate")
        chosen = alternatives[i]
        _, assignments = plan_evidence_batch(
            state, chosen, round_number=rnd, repairs=chosen,
            catalog=source_catalog(scene), model_alias=settings["model_alias"])
        dispatched = proposed_template_action(assignments)
    else:
        _require(branch == "reference", "unknown_branch")
    binding = bind_tasks(dispatched["params"]["tasks"], snapshot)
    _require(binding["valid"] and binding["task_ids"] == chosen
             and candidate["executed_task_ids"] == chosen, "branch_binding_mismatch")
    history = candidate["executed_history"]
    _require(len(history) == len(ep["trajectory"])
             and history[:-1] == ep["trajectory"][:-1]
             and history[-1]["attempt"] == rnd and _action(history[-1]) == dispatched,
             "received_prefix_changed")
    returned = history[-1]["result"]["subtask_results"]
    reviews = candidate["report_reviews"]
    _require(len(returned) == len(reviews) == len(chosen), "returned_cardinality")
    _require(all(r.get("status") == "accepted" and r.get("mode") == "llm_reviewed"
                 and r.get("actual_workproduct_immutable") is True for r in reviews),
             "unreviewed_feedback")
    cursor = 0
    def render(task, attempt, *, instruction, model_alias):
        nonlocal cursor
        report = deepcopy(returned[cursor])
        _require(task["task_id"] == chosen[cursor]
                 and report["subtask_index"] == cursor, "returned_binding")
        validate_recovery_delivery(task, attempt, report,
                                   instruction=instruction, model_alias=model_alias)
        cursor += 1
        return report

    received, execution = execute_received_batch(
        state, chosen, dispatched["params"]["tasks"], rnd=rnd, settings=settings,
        max_cost=limits["max_cost"], repeat_missing=failed, report_renderer=render)
    _require(received is not None and execution["returned"] == returned, "execution_mismatch")
    contract = execution["next"]
    _require(contract.get("action") is not None
             and contract["status"] == candidate["continuation_status"]
             and contract["reward_state"] == label["reward_state"], "next_reward_mismatch")
    reward = contract["reward_state"]
    ref = row["reference_action"]
    main_review = candidate["main_review"]
    _require(main_review.get("status") == "accepted"
             and main_review.get("mode") in REVIEWED_MODES
             and reward["scorable"] and action_valid(ref)
             and label["reference_action"] == ref
             and ref["action"] == contract["action"]["action"]
             and ref["params"] == contract["action"]["params"], "next_action_mismatch")
    if ref["action"] == "delegate_task":
        bound = bind_tasks(ref["params"]["tasks"], reward)
        _require(bound["valid"] and bound["task_ids"] == contract["next_task_ids"]
                 and not reward["can_complete"], "next_action_binding")
    else:
        from environment.evidence_semantics.support_trace import completion_reports
        proof = reward["goal_assessment"]
        delivered = completion_reports(proof, received.public_reports)
        _require(reward["can_complete"] and not completion_issues(
            ref, expected_answer=reward["expected_completion_answer"], delivered=delivered),
            "unsupported_completion")

    entries = [_history_batch(step["attempt"], step["result"]["subtask_results"])
               for step in history]
    visible = o1_history(entries)
    prompt = o1_prompt(scene, entries, attempt=rnd + 1,
                       max_attempts=rendering["max_attempts"], sub_model=rendering["sub_model"],
                       model_alias=rendering["model_alias"])
    _require(row["prompt"] == [{"role": "user", "content": prompt}]
             and not review_turn_surface({"input": {"subtask_history": visible}, "output": ref}),
             "public_prompt_drift")
    bindings = {step["attempt"]: scene["macro_graph"]["reference_waves"][step["attempt"] - 1]
                for step in history[:-1]}
    bindings[rnd] = chosen
    claims, = decision_claim_snapshots(
        audit_visible_claim_states(scene, history, task_ids_by_round=bindings),
        case_id=new_case, task_id=sid, decision_rounds=[rnd + 1],
    )
    _require(claims == candidate["claim_snapshot"], "claim_snapshot_drift")
    thinking = construct(row, label, claims, scene=scene)
    _require(thinking == candidate["thinking"], "thinking_drift")
    if (thinking["status"] != "constructed" or not safe_target(thinking.get("thinking"))
            or not safe_target(action_text(ref))):
        return None
    return {"schema": SCHEMA, "decision_id": did, "scene_id": sid,
            "source": "goal_disrupting", "state_type": "recovery_continuation",
            "scenario": None, "prompt": row["prompt"], "thinking": thinking["thinking"],
            **project_action(ref, thinking, enabled=project_completion_reasoning)}


def augment(source, audit_path, batch, rows, mapping, cases, labels, *,
            project_completion_reasoning=False):
    """Admit only matching reviewed rows; retain old splits and deduplicate prompts."""
    from train_maestro.evidence.data import index
    source, audit_path, batch = map(Path, (source, audit_path, batch))
    source_manifest = json.loads((source / "manifest.json").read_text())
    report_hash = file_digest(audit_path)
    audit = json.loads(audit_path.read_text())
    _require(audit.get("status") == "pass" and audit.get("private_only") is True
             and isinstance(audit.get("reviewed_candidates"), list), "review_audit_required")
    limits = audit["execution_limits"]
    _require(all(type(limits[k]) is int and limits[k] > 0 for k in ("max_rounds", "max_cost")),
             "invalid_limits")
    untrusted = batch / "goal_disrupting"
    for key, path in (("goal_disrupting_manifest", untrusted / "manifest.json"),
                      ("goal_disrupting_main_turns", untrusted / "main_turns.jsonl"),
                      ("goal_disrupting_published_episodes", untrusted / "episodes.jsonl"),
                      ("canonical_accepted_scenes", batch / "canonical/main/accepted_scenes.jsonl")):
        _require(file_digest(path) == source_manifest["source_sha256"][key], "source_drift:" + key)
    rendering = settings_for(untrusted / "main_turns.jsonl",
                             batch / "canonical/main/accepted_scenes.jsonl", "goal_disrupting")
    scenes = index(read_jsonl(source / "private/scenes.jsonl"), "task_id")
    case_index = index(cases, "case_id")
    parent_labels = {(r["case_id"], r["reward_state"]["decision_round"]): r
                     for r in labels if r.get("reward_state") is not None}
    round_index = index(read_jsonl(untrusted / "round_index.jsonl"), "round_sample_id")
    positions = {key: i for i, key in enumerate(round_index)}
    # Also reject duplication against base rows excluded by SFT filters.
    prompts = {d["prompt"][0]["content"] for d in read_jsonl(source / "decisions.jsonl")}
    seen = {r["decision_id"] for rr in rows.values() for r in rr}
    accepted, rejected = 0, []
    added = {s: 0 for s in rows}
    for candidate in audit["reviewed_candidates"]:
        if candidate.get("status") != "reviewed":
            continue
        cid, sid = candidate["parent_case_id"], candidate["scene_id"]
        _require(cid in case_index and sid in scenes and sid in mapping and cid in positions
                 and case_index[cid]["scene_id"] == sid, "unknown_parent")
        parent = case_index[cid]
        journal = json.loads((untrusted / "journal" / f"{positions[cid]:06d}.json").read_text())
        label = parent_labels[(cid, parent["intervention"]["decision_round"])]
        row = validate_candidate(candidate, scenes[sid], parent, journal, label, rendering, limits,
                                 project_completion_reasoning=project_completion_reasoning)
        did = candidate["decision_id"]
        _require(did not in seen, "duplicate_candidate_identity")
        seen.add(did)
        reason = None if row is not None else "recovery_thinking_requires_review"
        if row is not None and row["prompt"][0]["content"] in prompts:
            reason = "recovery_duplicate_prompt"
        if reason:
            rejected.append({"decision_id": did, "scene_id": sid, "reason": reason})
            continue
        prompts.add(row["prompt"][0]["content"])
        rows[mapping[sid]].append(row)
        added[mapping[sid]] += 1
        accepted += 1
    _require(file_digest(audit_path) == report_hash, "audit_changed")
    _require(accepted > 0, "no_admissible_recovery_rows")
    return {"audit_sha256": report_hash, "added_by_split": added,
            "rejected": len(rejected)}, rejected
