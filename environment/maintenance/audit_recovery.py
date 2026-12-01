"""Read-only offline execution audit of published recovery decisions.

Run after a fresh small batch. The generated summary is diagnostic only;
it never changes the source journals, Unified data, or training targets.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

from environment.untrusted.recovery_continuation import simulate_recovery_continuation


def _rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def run(root, *, limit=None, seed=17, max_cost=80, max_rounds=16):
    root = Path(root)
    scenes = {row["task_id"]: row for row in _rows(root / "trusted/main/accepted_scenes.jsonl")}
    published = _rows(root / "untrusted/episodes.jsonl")
    by_id = {row["round_sample_id"]: row for row in published}
    if len(by_id) != len(published):
        raise ValueError("duplicate_recovery_audit_episode")
    ids = sorted(by_id)
    if limit is not None:
        ids = sorted(random.Random(seed).sample(ids, min(limit, len(ids))))
    remaining = set(ids)
    status_counts = Counter()
    branch_counts = defaultdict(Counter)
    examples = []
    errors = []
    for path in sorted((root / "untrusted/journal").glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        sid = data.get("round_sample_id")
        if sid not in remaining:
            continue
        remaining.remove(sid)
        try:
            if data["status"] != "single_turn_accepted":
                raise ValueError("published_episode_missing_accepted_journal")
            episode = data["episode"]
            public = {k: v for k, v in episode.items() if k != "outcome"}
            public["round_sample_id"] = sid
            if public != by_id[sid]:
                raise ValueError("published_episode_journal_drift")
            result = simulate_recovery_continuation(
                scenes[episode["task_id"]], episode, data["private_audit"],
                max_cost=max_cost, max_rounds=max_rounds,
            )
            status_counts[result["status"]] += 1
            for name, branch in result["branches"].items():
                key = "alternate_recheck" if name.startswith("alternate_recheck_") else name
                outcome = (branch["next"]["status"] if branch["next"] is not None
                           else branch["status"])
                branch_counts[key][outcome] += 1
            # Keep a few concrete examples, including the first alternative.
            has_alternative = any(k.startswith("alternate_recheck_") for k in result["branches"])
            if result["status"] == "simulated" and (len(examples) < 3 or
                    (has_alternative and not any(e["has_alternative"] for e in examples))):
                examples.append({"round_sample_id": sid, "has_alternative": has_alternative,
                                 "branches": result["branches"]})
        except (ValueError, KeyError, TypeError) as exc:
            errors.append({"round_sample_id": sid, "error": str(exc)[:300]})
        if not remaining:
            break
    errors.extend({"round_sample_id": sid, "error": "missing_final_journal"}
                  for sid in sorted(remaining))
    return {
        "status": "pass" if not errors else "fail",
        "private_only": True, "release_policy": "diagnostic_only",
        "published_episodes": len(published), "sampled_episodes": len(ids),
        "case_statuses": dict(status_counts),
        "branch_next_statuses": {k: dict(v) for k, v in sorted(branch_counts.items())},
        "error_count": len(errors), "errors": errors, "examples": examples,
        "limits": ("One executed post-decision batch, with deterministic reports. "
                   "Alternate rechecks require an already eligible public conflict peer. "
                   "No reviewed continuation training rows or general OR paths."),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-cost", type=int, default=80)
    parser.add_argument("--max-rounds", type=int, default=16)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    result = run(args.batch_dir, limit=args.limit, seed=args.seed,
                 max_cost=args.max_cost, max_rounds=args.max_rounds)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["status"] != "pass":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
