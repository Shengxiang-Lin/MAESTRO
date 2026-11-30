"""Single-candidate scoring with native V1 failed-prompt propagation.

No fabricated rewards for failed Judge requests. The V1 agent-loop waits for
all sessions, marks the prompt group failed, and its replay buffer evicts it.
"""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from threading import Lock

from train_maestro.policy.global_judge import RUBRIC_VERSION, make_global_judge
from train_maestro.policy.semantic_judge import JudgeRequestError
from train_maestro.policy.trl_reward_adapter import normalize_action, o1_contract_reason


def decode_action(tokenizer, prompt_ids, response_ids):
    """Preserve thinking delimiters; strip only trailing generation stop IDs."""
    ids = list(response_ids)
    stop = {v for v in (tokenizer.eos_token_id, tokenizer.pad_token_id) if isinstance(v, int)}
    while ids and ids[-1] in stop:
        ids.pop()
    text = tokenizer.decode(ids, skip_special_tokens=False)
    # Some native chat templates prefill the opening thinking tag.
    if tokenizer.decode(list(prompt_ids)[-32:], skip_special_tokens=False).rstrip().endswith("<think>"):
        if not text.lstrip().startswith("<think>"):
            text = "<think>" + text
    return text


class CandidateScorer:
    def __init__(self, *, prompts, judge, diagnostics):
        self.prompts = prompts
        self.judge = judge
        self.path = Path(diagnostics)
        self.lock = Lock()

    def _write(self, entry):
        with self.lock, self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def score(self, *, sample_id, uid, session_id, text):
        if sample_id not in self.prompts:
            raise ValueError("Unknown MAESTRO reward identity: " + str(sample_id))
        action, wrapped = normalize_action(text)
        reason = o1_contract_reason(action)
        entry = {
            "rubric_version": RUBRIC_VERSION, "batch_id": str(uid), "group_index": 0,
            "candidate_index": int(session_id), "sample_id": sample_id,
            "valid": reason is None, "reason": reason, "reward_mode": "global",
            "raw_sha256": sha256(text.encode()).hexdigest(),
            "think_wrapper_normalized": wrapped, "judge_failure": None,
            "reward": -1.0 if reason else None, "judge_reward": None,
            "judge_dimensions": None, "severity": None, "severity_reason": None,
            "judge_reason": None, "assessment": None, "uncapped_reward": None,
            "diagnostic_issues": [], "judge_cached": False,
            "action_type": json.loads(action)["action"] if reason is None else None,
        }
        if reason is None:
            try:
                result = self.judge.score_many(self.prompts[sample_id], [action])[0]
            except JudgeRequestError as exc:
                entry["judge_failure"] = str(exc)
                self._write(entry)
                raise
            entry.update(
                reward=result["reward"], judge_reward=result["reward"],
                judge_dimensions=result["dimensions"], severity=result.get("severity"),
                severity_reason=result.get("severity_reason"), judge_reason=result.get("reason"),
                assessment=result.get("assessment"), uncapped_reward=result.get("uncapped_reward"),
                diagnostic_issues=result.get("diagnostic_issues", []),
                judge_cached=bool(result.get("cached")),
            )
        self._write(entry)
        return float(entry["reward"])


def build_scorer(sidecar, output_dir):
    config = json.loads(Path(sidecar).read_text(encoding="utf-8"))
    kwargs = dict(config["judge"])
    # The reward manager has a single bounded thread pool across all candidates.
    # The existing Judge's per-call pool therefore needs only one worker.
    kwargs["workers"] = 1
    kwargs["cache_path"] = str(Path(output_dir) / "judge_cache_v9.jsonl")
    return CandidateScorer(prompts=config["prompts"], judge=make_global_judge(**kwargs),
                           diagnostics=Path(output_dir) / "verl_rewards.jsonl")


def audit(path, group_size=8):
    from statistics import mean, pstdev
    groups = {}
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            groups.setdefault(row["batch_id"], []).append(row)
    complete, failed, incomplete = [], 0, 0
    for rows in groups.values():
        if any(r.get("judge_failure") for r in rows):
            failed += 1
        elif len(rows) != group_size or len({r["candidate_index"] for r in rows}) != group_size:
            incomplete += 1
        else:
            complete.append(rows)
    scored = [r for group in complete for r in group]
    return {
        "complete_scored_groups": len(complete), "judge_failed_groups": failed,
        "incomplete_groups": incomplete, "scored_candidates": len(scored),
        "valid_candidates": sum(r["valid"] for r in scored),
        "mean_reward": mean(r["reward"] for r in scored) if scored else None,
        "zero_variance_groups": sum(pstdev(r["reward"] for r in g) == 0 for g in complete),
        "severity_counts": dict(Counter(r["severity"] or "unknown" for r in scored if r["valid"])),
        "note": "Scored groups, not necessarily consumed by the learner; native staleness/refill metrics are separate.",
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("path")
    parser.add_argument("--group-size", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(audit(args.path, args.group_size), indent=2, ensure_ascii=False))
