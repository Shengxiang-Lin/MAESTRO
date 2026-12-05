"""Read-only audit of frozen supervision with the current Environment code.

This is a diagnostic comparison, NOT a data migration or a training exporter.
It verifies the frozen files, reconstructs visible claim snapshots from the
actual delivered history and recorded round bindings, and recomputes Thinking.
It intentionally keeps original actions and reward states immutable.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from environment.console import add_report_output, emit_report
from environment.persistence import file_digest as digest, read_jsonl
from environment.data_export.cases import validate_case_references
from environment.data_export.identity import canonical_case_id
from environment.data_export.decision_supervision import build
from environment.supervision.thinking.context import _index
from environment.supervision.thinking.constructor import construct
from environment.evidence_intervention.inspection.visible_claim_state import audit_visible_claim_states


def frozen_inputs(root):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    hashes = {}
    for group in ("base_file_sha256", "derived_file_sha256"):
        hashes.update(manifest[group])
    for group in ("private_context", "evidence_context", "decision_supervision"):
        hashes.update(manifest[group]["file_sha256"])
    thinking = manifest["thinking_supervision"]
    hashes[thinking["file"]] = thinking["sha256"]
    for name, expected in hashes.items():
        path = root / name
        if digest(path) != expected:
            raise ValueError("frozen_pilot_hash_mismatch:" + name)
    return manifest, len(hashes)


def replay_snapshot(case, scene, decision_round, old_snapshots):
    if decision_round == 1:
        return None
    cid = case["case_id"]
    clean_id = canonical_case_id(case["scene_id"])
    episode = (case["clean"] if case["kind"] == "clean" else
               {"trajectory": case["benign"]["received_prefix"]} if case["kind"] == "benign" and not case.get("untrusted")
               else case["untrusted"]["episode"])
    steps = [step for step in episode["trajectory"] if step["attempt"] < decision_round]
    bindings = {}
    for step in steps:
        if step["action"] != "delegate_task":
            continue
        rnd = step["attempt"]
        # The fault Case's final returned batch has its own binding.
        # Its earlier history is the immutable clean prefix.
        current = old_snapshots.get((cid, rnd+1))
        if current is None and case["kind"] in {"fault_injected", "benign"} and rnd+1 < decision_round:
            current = old_snapshots.get((clean_id, rnd+1))
        if current is None or current["task_id"] != case["scene_id"]:
            raise ValueError("frozen_pilot_missing_round_binding:" + cid)
        ids = [event["macro_task_id"] for event in current["report_events"]]
        if len(ids) != len(step["result"]["subtask_results"]):
            raise ValueError("frozen_pilot_round_binding_cardinality:" + cid)
        bindings[rnd] = ids
    audit = audit_visible_claim_states(scene, steps, task_ids_by_round=bindings)
    snap = next((s for s in audit["rounds"] if s["main_can_act_from_round"] == decision_round), None)
    if snap is None:
        raise ValueError("frozen_pilot_missing_replayed_snapshot:" + cid)
    return {**snap, "task_id": case["scene_id"], "round_sample_id": cid}


def run(root, *, sample_limit=6):
    root = Path(root)
    manifest, checked = frozen_inputs(root)
    decisions = read_jsonl(root / "decisions.jsonl")
    labels = read_jsonl(root / "private/decision_labels.jsonl")
    scenes = read_jsonl(root / "private/scenes.jsonl")
    cases = read_jsonl(root / "cases.jsonl")
    validate_case_references(cases, layout=manifest.get("case_layout"))
    by_scene = _index(scenes, lambda s: s["task_id"])
    by_case = _index(cases, lambda c: c["case_id"])
    by_label = _index(labels, lambda l: l["decision_id"])
    old_thinking = _index(read_jsonl(root / manifest["thinking_supervision"]["file"]),
                          lambda t: t["decision_id"])
    old_snapshots = _index(read_jsonl(root / "private/claim_state_supervision.jsonl"),
                           lambda s: (s["round_sample_id"], s["main_can_act_from_round"]))
    if set(old_thinking) != {d["decision_id"] for d in decisions}:
        raise ValueError("frozen_pilot_thinking_coverage")
    rows, eligibility = build(decisions, labels, scenes)
    stats = defaultdict(Counter)
    changed_status, samples, sampled = [], [], set()
    old_relations, new_relations = Counter(), Counter()
    by_state = defaultdict(Counter)
    state_samples = {}
    lengths = defaultdict(list)
    completion_fallbacks = []
    recovery_longest = []
    growth_samples = []
    for row in rows:
        did, cid, rnd = row["decision_id"], row["case_id"], row["decision_round"]
        case = by_case[cid]
        scene = by_scene[row["scene_id"]]
        group = ("canonical" if row["source"] == "canonical"
                 else "goal_preserving" if row["source"] == "goal_preserving" and not case.get("untrusted")
                 else case["untrusted"]["observable_scenario"]["scenario_id"])
        snap = replay_snapshot(case, scene, rnd, old_snapshots)
        if snap is not None:
            old = old_snapshots[(cid, rnd)]
            old_relations.update(e["relation"] for e in old["claim_relations"])
            new_relations.update(e["relation"] for e in snap["claim_relations"])
        item = construct(row, by_label[did], snap, scene=scene)
        prior = old_thinking[did]
        if prior["input_sha256"] != item["input_sha256"]:
            raise ValueError("frozen_pilot_action_identity_changed:" + did)
        counts = stats[group]
        state_key = (row["source"], row["state_type"], row["reference_action"]["action"])
        state_stats = by_state[state_key]
        state_stats["decisions"] += 1
        state_stats["old_" + prior["status"]] += 1
        state_stats["new_" + item["status"]] += 1
        if prior["status"] == item["status"] == "constructed":
            before, after = len(prior["thinking"]), len(item["thinking"])
            state_stats["paired_constructed"] += 1
            state_stats["old_characters"] += before
            state_stats["new_characters"] += after
            lengths[state_key].append((before, after, did))
            state_stats["grew"] += after > before
            for key in ("decision_relevant_claims", "unselected_claims",
                        "emitted_claims", "emitted_conflict_pairs",
                        "emitted_joint_repair_witnesses", "nonblocking_impact_statements",
                        "recovery_effect_statements", "operator_completion_replayed",
                        "operator_completion_fallback", "aggregated_claims",
                        "operator_reasoning_units", "recovery_compacted_claims",
                        "recovery_compact_units", "recovery_compacted_decisions",
                        "recovery_indexed_result_candidates", "emitted_atomic_claims"):
                state_stats[key] += item["diagnostics"].get(key, 0)
            if item["diagnostics"].get("operator_completion_fallback"):
                completion_fallbacks.append({
                    "decision_id": did, "reason": item["diagnostics"]["completion_replay_status"],
                    "thinking": item["thinking"]})
            state_stats["projectable_actions"] += int("action_reasoning_target" in item)
            if after > before or row["source"] == "goal_disrupting":
                detail = {"source": state_key[0], "state_type": state_key[1],
                          "action": state_key[2], "scenario": group,
                          "decision_id": did, "before_characters": before,
                          "after_characters": after, "growth_characters": after - before,
                          "thinking": item["thinking"], "diagnostics": item["diagnostics"]}
                if after > before:
                    growth_samples.append(detail)
                    growth_samples.sort(key=lambda x: (-x["growth_characters"], x["decision_id"]))
                    del growth_samples[12:]
                if row["source"] == "goal_disrupting":
                    recovery_longest.append(detail)
                    recovery_longest.sort(key=lambda x: (-x["after_characters"], x["decision_id"]))
                    del recovery_longest[12:]
            # Deterministic first representative for every lifecycle group,
            # independent of the scenario sample budget.
            state_samples.setdefault(state_key, {
                "source": state_key[0], "state_type": state_key[1], "action": state_key[2],
                "decision_id": did, "before_characters": before, "after_characters": after,
                "thinking": item["thinking"]})
        counts["decisions"] += 1
        counts["old_" + prior["status"]] += 1
        counts["new_" + item["status"]] += 1
        if prior["status"] != item["status"]:
            changed_status.append({"decision_id": did, "before": prior["status"],
                                   "after": item["status"], "reason": item.get("reason")})
        if item["status"] == "constructed":
            for key in ("emitted_conflict_pairs", "emitted_joint_repair_witnesses",
                        "dependency_impact_statements"):
                counts[key] += item["diagnostics"].get(key, 0)
            if group not in sampled and len(samples) < sample_limit:
                sampled.add(group)
                samples.append({"scenario": group, "decision_id": did,
                                "thinking": item["thinking"]})
        else:
            counts["reason:" + item["reason"]] += 1
    # Nearest-rank quantiles on paired successful samples, not a fixed
    # character budget or a token-length claim.
    from math import ceil
    for key, pairs in lengths.items():
        for index, name in ((0, "old"), (1, "new")):
            values = sorted(pair[index] for pair in pairs)
            for q, label in ((0.5, "p50"), (0.95, "p95"), (1, "max")):
                by_state[key][f"{name}_{label}_characters"] = values[ceil(q * len(values)) - 1]
    growth = sorted(({"source": key[0], "state_type": key[1], "action": key[2],
                      "decision_id": did, "before_characters": before,
                      "after_characters": after, "growth_characters": after - before}
                     for key, pairs in lengths.items() for before, after, did in pairs
                     if after > before), key=lambda x: (-x["growth_characters"], x["decision_id"]))[:12]
    # All inputs remain frozen; this output is only a comparison on stdout.
    _, after = frozen_inputs(root)
    if checked != after:
        raise ValueError("frozen_pilot_source_changed")
    return {"verified_files": checked, "decisions": len(rows),
            "eligible": eligibility["eligible_by_deterministic_checks"],
            "by_scenario": {k: dict(v) for k, v in sorted(stats.items())},
            "old_claim_relations": dict(old_relations), "new_claim_relations": dict(new_relations),
            "changed_status": changed_status, "samples": samples,
            "by_state": {"/".join(k): dict(v) for k, v in sorted(by_state.items())},
            "state_samples": [v for _, v in sorted(state_samples.items())],
            "largest_growth": growth,
            "largest_growth_samples": growth_samples,
            "longest_recovery_samples": recovery_longest,
            "completion_fallbacks": completion_fallbacks,
            "limits": "Read-only replay of frozen decisions and bindings. No LLM calls, new action reviews, reward replay, or proof of production capacity."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--sample-limit", type=int, default=7)
    add_report_output(parser)
    args = parser.parse_args(argv)
    emit_report("Supervision Audit", run(args.input_dir, sample_limit=args.sample_limit), args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
