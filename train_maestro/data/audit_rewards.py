"""Inspect actual Global Judge rollout rewards, not teacher similarity.

Run with a checkpoint directory or an explicit reward_diagnostics JSONL.
No LLM/GPU calls. Variance measures preference signal, not scoring accuracy.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean, pstdev

from train_maestro_8b.policy.global_judge import DIMENSIONS, RUBRIC_VERSION


def audit_diagnostics(path: str | Path) -> dict:
    root = Path(path)
    files = sorted(root.glob("reward_diagnostics*.jsonl")) if root.is_dir() else [root]
    if not files or not all(p.is_file() for p in files):
        raise FileNotFoundError(f"No reward diagnostics: {root}")
    groups = defaultdict(list)
    dimensions = defaultdict(list)
    severity, invalid = Counter(), Counter()
    rewards, valid_rewards, uncapped = [], [], []
    capped = cached = 0
    skipped_groups = set()
    skipped_candidates = 0
    diagnostic_issues = Counter()
    rubric_version = None
    supported = {RUBRIC_VERSION, "maestro.global_evidence_orchestration_judge.v7"}
    for file in files:
        with file.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                version = row.get("rubric_version")
                if version not in supported or (rubric_version is not None and version != rubric_version):
                    raise ValueError("Audit one supported Global Judge rubric version at a time")
                rubric_version = version
                reward = float(row["reward"])
                if not -1 <= reward <= 1:
                    raise ValueError("Invalid reward")
                group_key = (str(file), row["batch_id"], row["group_index"])
                if row.get("group_skipped"):
                    skipped_groups.add(group_key)
                    skipped_candidates += 1
                    continue
                rewards.append(reward)
                groups[group_key].append(row)
                diagnostic_issues.update(row.get("diagnostic_issues", []))
                if not row["valid"]:
                    invalid[row["reason"]] += 1
                    continue
                valid_rewards.append(reward)
                s = row.get("severity") or "unknown"
                severity[s] += 1
                raw = float(row["uncapped_reward"])
                uncapped.append(raw)
                capped += int(reward < raw - 1e-8)
                cached += int(bool(row.get("judge_cached")))
                for key in DIMENSIONS:
                    dimensions[key].append(float(row["judge_dimensions"][key]))
    if not rewards and not skipped_candidates:
        raise ValueError("Empty reward diagnostics")
    variances = [pstdev([r["reward"] for r in rows]) for rows in groups.values()]
    valid_variances = []
    for rows in groups.values():
        vals = [r["reward"] for r in rows if r["valid"]]
        if len(vals) >= 2:
            valid_variances.append(pstdev(vals))
    def stats(values):
        return {"count": len(values), "mean": round(mean(values), 6),
                "std": round(pstdev(values), 6), "min": min(values), "max": max(values)} if values else None
    return {
        "rubric_version": rubric_version,
        "files": len(files),
        "candidates": len(rewards) + skipped_candidates,
        "scored_candidates": len(rewards),
        "judge_skipped_candidates": skipped_candidates,
        "judge_skipped_groups": len(skipped_groups),
        "diagnostic_issues": dict(diagnostic_issues),
        "valid_actions": len(valid_rewards),
        "invalid_reasons": dict(invalid),
        "reward": stats(rewards),
        "valid_reward": stats(valid_rewards),
        "uncapped_valid_reward": stats(uncapped),
        "dimension_scores_0_to_10": {k: stats(dimensions[k]) for k in DIMENSIONS},
        "severity_counts": dict(severity),
        "capped_actions": capped,
        "cached_actions": cached,
        "groups": len(groups),
        "zero_variance_groups": sum(v <= 1e-8 for v in variances),
        "mean_group_std": round(mean(variances), 6) if variances else None,
        "groups_with_at_least_two_valid_actions": len(valid_variances),
        "zero_variance_valid_only_groups": sum(v <= 1e-8 for v in valid_variances),
        "mean_valid_only_group_std": round(mean(valid_variances), 6) if valid_variances else None,
        "interpretation": "Reward variance alone is not ranking accuracy; inspect concrete assessments and compare with independent labels.",
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Checkpoint directory or reward_diagnostics JSONL")
    args = parser.parse_args(argv)
    print(json.dumps(audit_diagnostics(args.input), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
