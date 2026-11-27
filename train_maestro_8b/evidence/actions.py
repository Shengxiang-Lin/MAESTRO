"""Independent reviewed orchestration supervision for Stage1.

Train: fixed-size stratified sample without replacement. Val/test: all reviewed
decisions. Both use the exact frozen Scene split of the evidence dataset.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import random

from train_maestro_8b.data.contracts import REVIEWED_MODES

ACTION_SCHEMA = "maestro.stage1_orchestration.v1"
CATEGORIES = ("normal", "recovery", "completion")
RATIOS = (40, 40, 20)


def orchestration_reference(decision):
    """Copy only the original reviewed O1 prompt and action, never private state."""
    if decision.get("source") not in {"clean", "untrusted"}:
        raise ValueError("invalid_orchestration_source")
    if decision.get("generation_mode") not in REVIEWED_MODES:
        return None
    prompt, action = decision.get("prompt"), decision.get("reference_action")
    if (not isinstance(prompt, list) or len(prompt) != 1
            or set(prompt[0]) != {"role", "content"} or prompt[0]["role"] != "user"
            or not isinstance(prompt[0]["content"], str) or not prompt[0]["content"].strip()):
        raise ValueError("invalid_orchestration_prompt")
    if (not isinstance(action, dict) or set(action) != {"action", "reasoning", "params"}
            or not isinstance(action["reasoning"], str) or not action["reasoning"].strip()
            or not isinstance(action["params"], dict)):
        raise ValueError("invalid_orchestration_reference")
    if action["action"] == "delegate_task":
        if not isinstance(action["params"].get("tasks"), list) or not action["params"]["tasks"]:
            raise ValueError("invalid_orchestration_delegation")
    elif action["action"] == "complete":
        if not isinstance(action["params"].get("answer"), str):
            raise ValueError("invalid_orchestration_completion")
    else:
        raise ValueError("invalid_orchestration_action")
    return {"prompt": prompt, "reference_action": action,
            "generation_mode": decision["generation_mode"]}



def category(source, action):
    if source == "clean" and action == "delegate_task":
        return "normal"
    if source == "untrusted" and action == "delegate_task":
        return "recovery"
    if source in {"clean", "untrusted"} and action == "complete":
        return "completion"
    raise ValueError("invalid_action_category")


def quotas(size):
    if size < len(CATEGORIES):
        raise ValueError("too few evidence rows for three action categories")
    raw = [size * ratio for ratio in RATIOS]
    counts = [value // 100 for value in raw]
    for i in sorted(range(len(counts)), key=lambda i: (-(raw[i] % 100), i))[:size-sum(counts)]:
        counts[i] += 1
    # Small smoke datasets must still cover all three categories.
    for i, count in enumerate(counts):
        if count == 0:
            donor = max(range(len(counts)), key=lambda j: counts[j])
            counts[donor] -= 1
            counts[i] += 1
    return dict(zip(CATEGORIES, counts))


def distribution(rows):
    return {name: sum(row["category"] == name for row in rows) for name in CATEGORIES}


def build_action_splits(decisions, mapping, *, train_size, seed):
    pools = defaultdict(list)
    skipped = Counter()
    seen = set()
    for decision in sorted(decisions, key=lambda row: row["decision_id"]):
        did, sid = decision["decision_id"], decision["scene_id"]
        if did in seen or sid not in mapping:
            raise ValueError("duplicate action decision or missing Scene split")
        seen.add(did)
        ref = orchestration_reference(decision)
        if ref is None:
            skipped[decision.get("generation_mode", "unknown")] += 1
            continue
        split = mapping[sid]
        source = decision["source"]
        pools[split].append({
            "schema": ACTION_SCHEMA, "scene_id": sid, "decision_id": did,
            "split": split, "source": source,
            "category": category(source, ref["reference_action"]["action"]), **ref,
        })
    target = quotas(train_size)
    rng = random.Random(seed)
    chosen = []
    for name in CATEGORIES:
        eligible = [row for row in pools["train"] if row["category"] == name]
        if len(eligible) < target[name]:
            raise ValueError(f"insufficient train {name} actions: need {target[name]}, have {len(eligible)}; no oversampling")
        chosen.extend(rng.sample(eligible, target[name]))
    rng.shuffle(chosen)
    selected = {"train": chosen, "val": pools["val"], "test": pools["test"]}
    for split, rows in selected.items():
        if not all(distribution(rows).values()):
            raise ValueError(f"missing action category in {split}: {distribution(rows)}")
    return selected, {
        "schema": ACTION_SCHEMA,
        "train_ratios_percent": dict(zip(CATEGORIES, RATIOS)),
        "train_quotas": target,
        "available_by_split": {key: distribution(pools[key]) for key in selected},
        "selected_by_split": {key: distribution(rows) for key, rows in selected.items()},
        "counts": {key: len(rows) for key, rows in selected.items()},
        "skipped_unreviewed": dict(sorted(skipped.items())),
    }


def validate_action_row(row, *, split=None):
    if row.get("schema") != ACTION_SCHEMA:
        raise ValueError("wrong action data schema; run evidence-export")
    if row.get("split") not in {"train", "val", "test"} or (split is not None and row["split"] != split):
        raise ValueError("wrong action Scene split")
    if not isinstance(row.get("scene_id"), str) or not isinstance(row.get("decision_id"), str):
        raise ValueError("missing action identity")
    ref = orchestration_reference(row)
    if ref is None or row["category"] != category(row["source"], ref["reference_action"]["action"]):
        raise ValueError("invalid reviewed action category")
    return row
