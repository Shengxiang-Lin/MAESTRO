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

from environment.console import add_report_output, emit_report
from environment.evidence_intervention.recovery_continuation import simulate_recovery_continuation
from environment.persistence import read_jsonl


def run(root, *, limit=None, seed=17, max_cost=80, max_rounds=16, review_config=None):
    root = Path(root)
    scenes = {row["task_id"]: row for row in read_jsonl(root / "canonical/main/accepted_scenes.jsonl")}
    published = read_jsonl(root / "goal_disrupting/episodes.jsonl")
    review_kwargs = _review_settings(root, review_config, max_rounds) if review_config else None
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
    reviewed_candidates = []
    review_counts = Counter()
    review_limit = limit if limit is not None else 12
    for path in sorted((root / "goal_disrupting/journal").glob("*.json")):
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
            if review_kwargs is not None and result["status"] == "simulated":
                from environment.evidence_intervention.recovery_review import review_recovery_continuation
                for branch in result["branches"]:
                    if branch not in {"reference", "missing_retry"} and not branch.startswith("alternate_recheck_"):
                        continue
                    if sum(review_counts.values()) >= review_limit:
                        break
                    execution = result["branches"][branch]
                    if execution.get("status") != "executed" or not (execution.get("next") or {}).get("action"):
                        continue
                    alternate = int(branch.rsplit("_", 1)[1]) - 1 if branch.startswith("alternate_recheck_") else None
                    candidate = review_recovery_continuation(
                        scenes[episode["task_id"]], episode, data["private_audit"],
                        parent_case_id=sid, max_cost=max_cost, alternate_index=alternate,
                        repeat_missing=branch == "missing_retry",
                        **review_kwargs,
                    )
                    review_counts[candidate["status"]] += 1
                    reviewed_candidates.append(candidate)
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
        "execution_limits": {"max_cost": max_cost, "max_rounds": max_rounds},
        "published_episodes": len(published), "sampled_episodes": len(ids),
        "case_statuses": dict(status_counts),
        "branch_next_statuses": {k: dict(v) for k, v in sorted(branch_counts.items())},
        "error_count": len(errors), "errors": errors, "examples": examples,
        **({"review_budget": review_limit, "review_statuses": dict(review_counts),
            "reviewed_candidates": reviewed_candidates} if review_kwargs is not None else {}),
        "limits": ("One executed post-decision batch, with deterministic reports. "
                   "Alternate rechecks require an already eligible public conflict peer. "
                   "No reviewed continuation training rows or general OR paths."),
    }


def _review_settings(root, config_path, max_rounds):
    """Reuse the existing model endpoints and exact original prompt settings."""
    from environment.evidence_intervention.config import load_config
    from environment.authoring.clients import review_clients
    from environment.data_export.source_io import settings_for
    cfg = load_config(config_path)
    frozen = settings_for(root / "goal_disrupting/main_turns.jsonl",
                          root / "canonical/main/accepted_scenes.jsonl", "goal_disrupting")
    if max_rounds != frozen["max_attempts"]:
        raise ValueError("review_recovery_prompt_budget_mismatch")
    # The client constructor calls its author endpoint api_base.
    def pair(prefix):
        return review_clients(
            api_base=cfg[prefix + "author_api_base"],
            author_model=cfg[prefix + "author_model"],
            critic_api_base=cfg[prefix + "critic_api_base"],
            critic_model=cfg[prefix + "critic_model"],
            api_key_env=cfg[prefix + "api_key_env"],
            temperature=cfg[prefix + "temperature"],
            author_max_tokens=cfg[prefix + "author_max_tokens"],
            critic_max_tokens=cfg[prefix + "critic_max_tokens"],
        )
    author, critic = pair("")
    report_author, report_critic = pair("report_")
    return dict(author=author, critic=critic, report_author=report_author,
                report_critic=report_critic, sub_model=frozen["sub_model"],
                max_rounds=max_rounds, max_revisions=min(
                    cfg["main_max_revisions"], cfg["report_max_revisions"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--max-cost", type=int, default=80)
    parser.add_argument("--max-rounds", type=int, default=16)
    parser.add_argument("--review-config", help="Goal-disrupting YAML for optional bounded LLM review")
    add_report_output(parser)
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    result = run(args.batch_dir, limit=args.limit, seed=args.seed,
                 max_cost=args.max_cost, max_rounds=args.max_rounds,
                 review_config=args.review_config)
    emit_report("Recovery Audit", result, args.output)
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
