"""Reviewed paired actions and independent terminal supervision.

Only clean terminal decisions enter the auxiliary training pool.
All reviewed held-out actions are retained for independent diagnostics.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import random

from train_maestro_8b.data.contracts import REVIEWED_MODES

ACTION_SCHEMA = "maestro.stage1_orchestration.v1"
CATEGORIES = ("normal", "recovery", "completion")
COMPLETION_PERCENT = 20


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


def distribution(rows):
    return {name: sum(row["category"] == name for row in rows) for name in CATEGORIES}


def action_record(decision, split):
    ref = orchestration_reference(decision)
    if ref is None:
        return None
    source = decision["source"]
    return {"schema": ACTION_SCHEMA, "scene_id": decision["scene_id"],
            "decision_id": decision["decision_id"], "split": split,
            "source": source, "category": category(source, ref["reference_action"]["action"]),
            **ref}


def completion_quota(size):
    # Nearest integer to 20%, at least one terminal example.
    if size < 3:
        raise ValueError("too few pairs for complementary supervision")
    return max(1, (size + 2) // 5)


def epoch_plan(size, completion_count, *, seed, epoch):
    """Each pair appears once/epoch, both sides across consecutive epochs.

    Completion replaces an action slot, not an evidence slot. The replacement
    positions are disjoint across the two epochs of a cycle, so each pair has
    at least one matching action exposure. Rotate distinct terminal targets
    without replacement within each epoch.
    """
    quota = completion_quota(size)
    if completion_count < quota:
        raise ValueError(f"insufficient clean completion pool: need {quota}, have {completion_count}")
    order = list(range(size))
    random.Random(seed).shuffle(order)
    halves = (order[:size//2], order[size//2:])
    phase = epoch % 2
    # Split the auxiliary budget over both context directions.
    left = quota // 2
    right = quota - left
    selected = (halves[0][phase*left:(phase+1)*left] +
                halves[1][phase*right:(phase+1)*right])
    if len(selected) != quota:
        raise ValueError("cannot allocate disjoint completion slots")
    terminals = list(range(completion_count))
    random.Random(seed + 1).shuffle(terminals)
    offset = (epoch * quota) % completion_count
    terminal_indices = (terminals + terminals)[offset:offset+quota]
    replacements = dict(zip(selected, terminal_indices))
    clean = set(halves[phase])
    return [("clean" if i in clean else "untrusted", replacements.get(i))
            for i in range(size)]


def build_action_splits(decisions, mapping, *, train_size, seed):
    pools = defaultdict(list)
    skipped = Counter()
    seen = set()
    for decision in sorted(decisions, key=lambda row: row["decision_id"]):
        did, sid = decision["decision_id"], decision["scene_id"]
        if did in seen or sid not in mapping:
            raise ValueError("duplicate action decision or missing Scene split")
        seen.add(did)
        split = mapping[sid]
        row = action_record(decision, split)
        if row is None:
            skipped[decision.get("generation_mode", "unknown")] += 1
            continue
        pools[split].append(row)
    terminals = [r for r in pools["train"]
                 if r["source"] == "clean" and r["category"] == "completion"]
    plan = epoch_plan(train_size, len(terminals), seed=seed, epoch=0)
    selected = {"train": terminals, "val": pools["val"], "test": pools["test"]}
    for split in ("val", "test"):
        if not all(distribution(selected[split]).values()):
            raise ValueError(f"missing action category in {split}: {distribution(selected[split])}")
    return selected, {
        "schema": ACTION_SCHEMA,
        "train_policy": "complementary_paired_actions_with_clean_terminal_replacement",
        "completion_percent": COMPLETION_PERCENT,
        "train_pairs_per_epoch": train_size,
        "train_action_slots_per_epoch": train_size,
        "terminal_replacements_per_epoch": sum(index is not None for _, index in plan),
        "paired_action_slots_per_epoch": sum(index is None for _, index in plan),
        "available_by_split": {key: distribution(pools[key]) for key in selected},
        "auxiliary_train_pool": distribution(terminals),
        "heldout_action_counts": {key: distribution(selected[key]) for key in ("val", "test")},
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
