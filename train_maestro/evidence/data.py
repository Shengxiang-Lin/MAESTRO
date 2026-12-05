"""Independent Stage1 evidence-aware orchestration SFT from frozen Unified."""
from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from environment.data_export.audit import audit_output
from environment.evidence_intervention.rewards.decision_reward_state import completion_context_matches
from environment.data_export.splits import make_splits, load_splits
from environment.persistence import read_jsonl, file_digest, write_json_atomic, write_jsonl_atomic
from train_maestro.data.contracts import REVIEWED_MODES, matching_reference_label, require_separate_output
from train_maestro.data.sampling import (SOURCES, select_training_rows, select_lifecycle_rows,
                                         select_lifecycle_budget, lifecycle_group)

SCHEMA = "maestro.orchestration_sft"
TARGET_TYPE = "structured_thinking_and_reference_action"
SPLITS = ("train", "val", "test")
DATA_FILES = (*tuple(s + ".jsonl" for s in SPLITS), "splits.json", "rejections.jsonl", "examples.json")
DEFAULT_SOURCE = Path("environment/data/batches/final_500_10000/unified")
DEFAULT_OUTPUT = Path("workspace/maestro/final_500_10000/stage1_sft")


def index(rows, key):
    result = {}
    for row in rows:
        identity = row[key]
        if not isinstance(identity, str) or not identity or identity in result:
            raise ValueError("invalid_or_duplicate_identity:" + key)
        result[identity] = row
    return result


def original_prompt(row):
    prompt = row["prompt"]
    if (not isinstance(prompt, list) or len(prompt) != 1
            or not isinstance(prompt[0], dict)
            or set(prompt[0]) != {"role", "content"} or prompt[0]["role"] != "user"
            or not isinstance(prompt[0]["content"], str) or not prompt[0]["content"].strip()):
        raise ValueError("invalid_original_o1_prompt")
    return prompt


def action_valid(action):
    if (not isinstance(action, dict) or set(action) != {"action", "reasoning", "params"}
            or not isinstance(action["reasoning"], str) or not action["reasoning"].strip()
            or not isinstance(action["params"], dict)):
        return False
    params = action["params"]
    if action["action"] == "complete":
        return set(params) == {"answer"} and isinstance(params["answer"], str) and bool(params["answer"].strip())
    if action["action"] != "delegate_task" or set(params) != {"tasks"} or not isinstance(params["tasks"], list) or not params["tasks"]:
        return False
    return all(isinstance(t, dict) and set(t) == {"task_instruction", "context", "model", "tools"}
               and all(isinstance(t[k], str) for k in ("task_instruction", "context", "model"))
               and t["task_instruction"].strip() and t["model"].strip()
               and isinstance(t["tools"], list) and all(isinstance(v, str) for v in t["tools"])
               for t in params["tasks"])


def action_text(action):
    if not action_valid(action):
        raise ValueError("invalid_reference_action")
    return json.dumps(action, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def safe_target(text):
    return isinstance(text, str) and bool(text.strip()) and not any(
        tag in text for tag in ("<think>", "</think>", "<|"))


def project_action(reference, thinking, *, enabled=False):
    """Only change the rationale of an independently replayed completion.

    Preserve executable parameters and retain the reference for audit.
    Unprojectable rows keep their original supervised action.
    """
    from copy import deepcopy
    if not enabled or "action_reasoning_target" not in thinking:
        return {"action": reference}
    rationale = thinking["action_reasoning_target"]
    if (thinking.get("status") != "constructed" or reference["action"] != "complete"
            or rationale not in {
                "The received operands support all requested outputs; further retrieval is unnecessary.",
                "The received evidence supports completion without resolving the remaining nonblocking discrepancies."
            }):
        raise ValueError("invalid_verified_action_projection")
    target = deepcopy(reference)
    target["reasoning"] = rationale
    if not action_valid(target) or not safe_target(action_text(target)):
        raise ValueError("unsafe_projected_action")
    return {"action": target, "reference_action": deepcopy(reference),
            "action_projection": "verified_public_completion"}


def build_rows(decisions, thinking, supervision, labels, cases, mapping, *, include_canonical=False,
               project_completion_reasoning=False):
    """Join only at the decision boundary; never include teacher state in input."""
    indexes = [index(rows, "decision_id") for rows in (decisions, thinking, supervision, labels)]
    ds, ts, ss, ls = indexes
    if any(set(i) != set(ds) for i in indexes[1:]):
        raise ValueError("sft_decision_coverage_mismatch")
    cs = index(cases, "case_id")
    rows, rejected = {s: [] for s in SPLITS}, []
    prompts = set()
    for did, d in ds.items():
        t, s, l = ts[did], ss[did], ls[did]
        sid, cid = d["scene_id"], d["case_id"]
        if (any(v.get("scene_id") != sid for v in (t, s, l))
                or any(v.get("source") != d["source"] for v in (t, s))
                or s.get("case_id") != cid or l.get("case_id") != cid
                or s.get("decision_round") != d["decision_round"]
                or s.get("generation_mode") != d["generation_mode"]
                or s.get("state_type") != t.get("state_type")
                or not matching_reference_label(d, l)
                or cs[cid].get("scene_id") != sid):
            raise ValueError("sft_decision_identity_mismatch:" + did)
        if d["source"] == "canonical" and not include_canonical:
            rejected.append({"decision_id": did, "scene_id": sid, "reason": "canonical_reference_only"})
            continue
        if d["source"] not in (*SOURCES, "canonical"):
            raise ValueError("unknown_sft_decision_source:" + str(d["source"]))
        state = l.get("reward_state") or {}
        if not completion_context_matches(state):
            raise ValueError("sft_completion_context_mismatch:" + did)
        reason = None
        if t["status"] != "constructed":
            reason = "thinking_requires_review"
        elif s.get("eligible_by_deterministic_checks") is not True:
            reason = "orchestration_checks_failed"
        elif d["generation_mode"] not in REVIEWED_MODES:
            reason = "unreviewed_action"
        elif state.get("scorable") is not True or state.get("decision_round") != d["decision_round"]:
            reason = "unscorable_action"
        elif not action_valid(d["reference_action"]):
            reason = "invalid_action"
        elif not safe_target(t.get("thinking")) or not safe_target(action_text(d["reference_action"])):
            reason = "unsafe_response"
        if reason:
            rejected.append({"decision_id": did, "scene_id": sid, "reason": reason})
            continue
        prompt = original_prompt(d)
        content = prompt[0]["content"]
        if content in prompts:
            raise ValueError("duplicate_sft_prompt:" + did)
        prompts.add(content)
        scenario = ((cs[cid].get("intervention") or {}).get("observable_scenario") or {}).get("scenario_id")
        rows[mapping[sid]].append({
            "schema": SCHEMA, "decision_id": did, "scene_id": sid,
            "source": d["source"],
            "state_type": t["state_type"], "scenario": scenario,
            "prompt": prompt, "thinking": t["thinking"],
            **project_action(d["reference_action"], t, enabled=project_completion_reasoning),
        })
    return rows, rejected


def export_dataset(source, output, *, seed=17, split_map=None, train_fraction=1.0, sampling_seed=17,
                   recovery_audit=None, recovery_batch_dir=None, include_canonical=False,
                   project_completion_reasoning=False, train_budget=None, lifecycle_weights=None):
    source, output = Path(source).resolve(), Path(output).resolve()
    require_separate_output(source, output)
    source_hash = file_digest(source / "manifest.json")
    audit_output(source, verify_manifest=True, require_production=True)
    cases = read_jsonl(source / "cases.jsonl")
    scenes = [c["scene_id"] for c in cases if c["source"] == "canonical"]
    split = load_splits(Path(split_map), scenes) if split_map else make_splits(scenes, seed=seed)
    labels = read_jsonl(source / "private/decision_labels.jsonl")
    rows, rejected = build_rows(read_jsonl(source / "decisions.jsonl"),
        read_jsonl(source / "views/thinking.jsonl"),
        read_jsonl(source / "views/orchestration_supervision.jsonl"),
        labels, cases, split["scene_to_split"], include_canonical=include_canonical,
        project_completion_reasoning=project_completion_reasoning)
    recovery = None
    if recovery_audit is not None:
        from .recovery import augment
        if recovery_batch_dir is None:
            recovery_batch_dir = source.parent
        recovery, extra_rejections = augment(source, recovery_audit, recovery_batch_dir,
                                             rows, split["scene_to_split"], cases, labels,
                                             project_completion_reasoning=project_completion_reasoning)
        rejected.extend(extra_rejections)
    elif recovery_batch_dir is not None:
        raise ValueError("recovery_batch_dir_requires_recovery_audit")
    from environment.tool_coverage import row_tool_coverage
    available_tool_coverage = {s: row_tool_coverage(rows[s], action_key="action") for s in SPLITS}
    if train_budget is not None or lifecycle_weights is not None:
        if not include_canonical or train_fraction != 1.0:
            raise ValueError("lifecycle_budget_requires_canonical_and_unit_train_fraction")
        rows, sampling = select_lifecycle_budget(rows, budget=train_budget,
                                                 weights=lifecycle_weights, seed=sampling_seed)
    elif include_canonical:
        rows, sampling = select_lifecycle_rows(rows, fraction=train_fraction, seed=sampling_seed)
    else:
        rows, sampling = select_training_rows(rows, fraction=train_fraction, seed=sampling_seed,
                                              identity=lambda r: r["decision_id"], source=lambda r: r["source"])
    if any(not rows[s] for s in SPLITS):
        raise ValueError("empty_sft_split")
    if file_digest(source / "manifest.json") != source_hash:
        raise ValueError("unified_manifest_changed")
    # Recheck every frozen sidecar before publication, not just the manifest.
    audit_output(source, verify_manifest=True, require_production=True)
    output.mkdir(parents=True, exist_ok=False)
    for s in SPLITS:
        write_jsonl_atomic(output / (s + ".jsonl"), rows[s])
    write_jsonl_atomic(output / "rejections.jsonl", rejected)
    write_json_atomic(output / "splits.json", split, trailing_newline=True)
    examples = {}
    for row in rows["train"]:
        key = row["scenario"] or row["state_type"]
        examples.setdefault(key, [])
        if len(examples[key]) < 2:
            examples[key].append(row)
    write_json_atomic(output / "examples.json", examples, trailing_newline=True)
    summary = {"schema": SCHEMA, "target_type": TARGET_TYPE, "source": str(source),
               "manifest_sha256": source_hash, "counts": {s: len(rows[s]) for s in SPLITS},
               "rejections": dict(Counter(r["reason"] for r in rejected)),
               "sampling": sampling,
               "coverage": {s: {k: dict(Counter(r[k] or "none" for r in rows[s]))
                                for k in ("source", "state_type", "scenario")}
                            | {"action": dict(Counter(r["action"]["action"] for r in rows[s]))}
                            for s in SPLITS},
               "file_sha256": {name: file_digest(output / name) for name in DATA_FILES}}
    summary["execution_coverage"] = {
        "available": available_tool_coverage,
        "selected": {s: row_tool_coverage(rows[s], action_key="action") for s in SPLITS}}
    if train_budget is not None:
        for s in SPLITS:
            summary["coverage"][s]["lifecycle_group"] = dict(Counter(lifecycle_group(r) for r in rows[s]))
    if project_completion_reasoning:
        summary["action_projection"] = {
            "mode": "verified_public_completion",
            "counts": {split: sum(r.get("action_projection") == "verified_public_completion"
                                  for r in rows[split]) for split in SPLITS}}
    if recovery is not None:
        summary["recovery_augmentation"] = recovery
    write_json_atomic(output / "summary.json", summary, trailing_newline=True)
    return summary


def verify_dataset(root):
    root = Path(root)
    summary = json.loads((root / "summary.json").read_text())
    if (summary.get("schema") != SCHEMA or summary.get("target_type") != TARGET_TYPE
            or set(summary.get("file_sha256", {})) != set(DATA_FILES)):
        raise ValueError("invalid_orchestration_sft_manifest")
    for name, expected in summary["file_sha256"].items():
        if file_digest(root / name) != expected:
            raise ValueError("sft_checksum_mismatch:" + name)
    return summary


def prepare_dataset(source, output, *, seed=17, split_map=None, train_fraction=1.0, sampling_seed=17,
                    recovery_audit=None, recovery_batch_dir=None, include_canonical=False,
                    project_completion_reasoning=False, train_budget=None, lifecycle_weights=None):
    source, output = Path(source).resolve(), Path(output).resolve()
    require_separate_output(source, output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".sft-", dir=output.parent) as directory:
        candidate = Path(directory) / "dataset"
        summary = export_dataset(source, candidate, seed=seed, split_map=split_map,
                                 train_fraction=train_fraction, sampling_seed=sampling_seed,
                                 recovery_audit=recovery_audit, recovery_batch_dir=recovery_batch_dir,
                                 include_canonical=include_canonical,
                                 project_completion_reasoning=project_completion_reasoning,
                                 train_budget=train_budget, lifecycle_weights=lifecycle_weights)
        if output.exists():
            previous = verify_dataset(output)
            if previous != summary:
                raise ValueError("existing_sft_dataset_differs; use a fresh output")
        else:
            candidate.rename(output)
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--split-map")
    p.add_argument("--recovery-audit", type=Path,
                   help="Explicitly admit replay-validated reviewed recovery candidates")
    p.add_argument("--recovery-batch-dir", type=Path,
                   help="Matching original generation batch (default: parent of Unified)")
    p.add_argument("--include-canonical", action="store_true",
                   help="Use lifecycle coverage: keep initial and completion; sample other states")
    p.add_argument("--project-completion-reasoning", action="store_true",
                   help="Use verified concise completion rationale; retain original reference action")
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--train-fraction", type=float, default=1.0)
    p.add_argument("--sampling-seed", type=int, default=17)
    p.add_argument("--train-budget", type=int)
    p.add_argument("--lifecycle-weights", type=json.loads, help="JSON mapping of integer percentages summing to 100")
    args = p.parse_args(argv)
    print(json.dumps(prepare_dataset(args.source_dir, args.output_dir, seed=args.seed,
                                    split_map=args.split_map, train_fraction=args.train_fraction,
                                    sampling_seed=args.sampling_seed, recovery_audit=args.recovery_audit,
                                    recovery_batch_dir=args.recovery_batch_dir, include_canonical=args.include_canonical,
                                    project_completion_reasoning=args.project_completion_reasoning,
                                    train_budget=args.train_budget, lifecycle_weights=args.lifecycle_weights), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
