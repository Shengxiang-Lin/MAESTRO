"""Optional Environment teacher-analysis pass over frozen O1 decisions.

Author and Critic receive only the original public policy prompt and the
reviewed action. The analysis is a synthetic supervision target, NOT an
observed model's hidden chain of thought. No private reward/Gold state or
fault labels are passed to either model. An unsuccessful review never
mutates or removes the original decision. Output is an independent sidecar
bound to the input manifest and supervision view.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re

from .audit import audit_output
from .decision_supervision import VIEW, _inputs, build
from .source_io import digest, read_jsonl

SCHEMA = "maestro.reviewed_decision_analysis.v1"
AUTHOR_SYSTEM = """Write a concise investigator's decision analysis for a
Main Agent solving the original question using only the already received
Sub-Agent reports. Explain the current task progress, what the visible
evidence supports or leaves unresolved, and why the supplied next action
addresses that need. Do not invent a past attempt, a fault, new evidence, a
successful verification, a tool result or a future finding. For a first-round
decision, plan from the question only. For a completion, connect all required
outputs to visible evidence or an explicit valid derivation; do not use the
reference answer as independent evidence. If evidence is insufficient, return
an empty analysis. Do not copy the action reasoning verbatim, include JSON
actions, tool-call syntax, headings, or private teacher language. Return
exactly one JSON object with a single string field: thinking."""
CRITIC_SYSTEM = """Check a proposed synthetic decision analysis against the
original public question, history and frozen next action. Do not accept a
claim merely because the frozen action contains it. Reject invented or
misattributed evidence, false certainty, fabricated earlier failures,
unnecessary rechecking, incorrect calculations, omitted decisive constraints,
or a rationale that motivates a different action. In a completion check that
the proposed analysis justifies all outputs using public facts or valid
derivation. A first-round plan must not assert prior results. Check only
the proposed analysis, not an alternative action. Return exactly
{"verdict":"pass" or "reject","grounded":true or false,
"action_aligned":true or false,"reason":"short explanation"}."""
_BAD = re.compile(r"<\/?think>|<\|[^>]*\|>|\b(?:gold answer|oracle|teacher-only|fault injection|reference action|private state|macro graph)\b", re.I)


def _hash_json(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                             separators=(",", ":")).encode()).hexdigest()


def _normalized(text):
    return " ".join(text.casefold().split())


def thinking_issues(thinking, action):
    if not isinstance(thinking, str) or not 20 <= len(thinking.strip()) <= 2400:
        return ["invalid_thinking_length"]
    if _BAD.search(thinking):
        return ["thinking_control_or_private_language"]
    if _normalized(thinking) == _normalized(action["reasoning"]):
        return ["copied_action_reasoning"]
    if re.search(r'"(?:action|params)"\s*:', thinking):
        return ["thinking_contains_action_json"]
    return []


def author_one(row, author, critic, *, max_revisions=2):
    base = {
        "schema": SCHEMA, "decision_id": row["decision_id"],
        "scene_id": row["scene_id"], "source": row["source"],
        "state_type": row["state_type"],
        "input_sha256": _hash_json([row["prompt"], row["reference_action"]]),
    }
    if not row["eligible_by_deterministic_checks"]:
        return {**base, "status": "skipped_reference_review", "attempts": 0}
    # Explicit allowlist. Never include row metadata/private labels in requests.
    public = {"public_prompt": row["prompt"], "next_action": row["reference_action"]}
    feedback = []
    for attempt in range(1, max_revisions + 2):
        try:
            draft = author.complete_json(AUTHOR_SYSTEM, json.dumps({
                **public, "previous_review_feedback": feedback[-1:],
            }, ensure_ascii=False))
            thinking = (draft.get("thinking") if isinstance(draft, dict)
                        and set(draft) == {"thinking"} else None)
            issues = thinking_issues(thinking, row["reference_action"])
            if issues:
                feedback.append("; ".join(issues))
                continue
            thinking = thinking.strip()
            review = critic.complete_json(CRITIC_SYSTEM, json.dumps({
                **public, "proposed_thinking": thinking,
            }, ensure_ascii=False))
            if (isinstance(review, dict) and review.get("verdict") == "pass"
                    and review.get("grounded") is True
                    and review.get("action_aligned") is True
                    and isinstance(review.get("reason"), str)):
                return {**base, "status": "accepted", "attempts": attempt,
                        "thinking": thinking, "review": review}
            feedback.append(str(review.get("reason", "invalid_review"))
                            if isinstance(review, dict) else "invalid_review")
        except Exception as exc:
            # Retain the error category only: backend errors may contain
            # endpoint credentials or raw request contents.
            feedback.append("backend_error:" + type(exc).__name__)
    return {**base, "status": "rejected", "attempts": max_revisions + 1,
            "review_feedback": [x[:400] for x in feedback]}


def run(root, output, *, author, critic, author_model, critic_model,
        workers=10, max_revisions=2, limit_per_state=None):
    root, output = Path(root), Path(output)
    if workers < 1 or max_revisions < 0 or (
            limit_per_state is not None and limit_per_state < 1):
        raise ValueError("invalid_analysis_generation_budget")
    # Never mutate the input dataset, even when generation is interrupted.
    if output.resolve() == root.resolve() or root.resolve() in output.resolve().parents:
        raise ValueError("analysis_output_must_be_outside_unified")
    audit_output(root, verify_manifest=True)
    rows, _ = build(*_inputs(root))
    selected = []
    counts = Counter()
    for row in sorted(rows, key=lambda r: _hash_json(r["decision_id"])):
        key = (row["source"], row["state_type"])
        if limit_per_state is not None and counts[key] >= limit_per_state:
            continue
        counts[key] += 1
        selected.append(row)
    signature = {
        "schema": SCHEMA, "input_manifest_sha256": digest(root / "manifest.json"),
        "input_view_sha256": digest(root / VIEW) if (root / VIEW).exists() else None,
        "selection_sha256": _hash_json([r["decision_id"] for r in selected]),
        "author_model": author_model, "critic_model": critic_model,
        "max_revisions": max_revisions, "limit_per_state": limit_per_state,
        "prompt_contract_sha256": _hash_json([AUTHOR_SYSTEM, CRITIC_SYSTEM]),
    }
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "manifest.json"
    journal = output / "reviewed_analysis.jsonl"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != signature:
            raise ValueError("analysis_resume_manifest_mismatch")
    else:
        if any(output.iterdir()):
            raise ValueError("analysis_output_not_empty")
        manifest.write_text(json.dumps(signature, indent=2) + "\n", encoding="utf-8")
    existing = read_jsonl(journal) if journal.exists() else []
    expected = {row["decision_id"]: row for row in selected}
    done = {}
    for item in existing:
        did = item["decision_id"]
        if did in done or did not in expected:
            raise ValueError("analysis_resume_identity_mismatch")
        row = expected[did]
        if item["input_sha256"] != _hash_json([row["prompt"], row["reference_action"]]):
            raise ValueError("analysis_resume_input_drift")
        if item["status"] not in {"accepted", "rejected", "skipped_reference_review"}:
            raise ValueError("analysis_resume_status_invalid")
        if item["status"] == "accepted" and thinking_issues(
                item.get("thinking"), row["reference_action"]):
            raise ValueError("analysis_resume_invalid_thinking")
        done[did] = item
    pending = [row for row in selected if row["decision_id"] not in done]
    from tqdm.auto import tqdm
    with journal.open("a", encoding="utf-8") as handle, ThreadPoolExecutor(
            max_workers=workers) as pool:
        for item in tqdm(pool.map(lambda row: author_one(
                row, author, critic, max_revisions=max_revisions), pending),
                total=len(pending), desc="Reviewed decision analysis", unit="decision"):
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
            handle.flush()
            done[item["decision_id"]] = item
    stats = Counter()
    full = output / "full_response_supervision.jsonl"
    tmp = full.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for row in selected:
            item = done[row["decision_id"]]
            stats[(row["source"], row["state_type"], item["status"])] += 1
            if item["status"] == "accepted":
                handle.write(json.dumps({
                    "schema": SCHEMA, "decision_id": row["decision_id"],
                    "scene_id": row["scene_id"], "source": row["source"],
                    "state_type": row["state_type"],
                    "prompt": row["prompt"],
                    "target": {"thinking": item["thinking"],
                               "action": row["reference_action"]},
                }, ensure_ascii=False) + "\n")
    tmp.replace(full)
    report = {"schema": SCHEMA, "selected": len(selected),
              "accepted": sum(v for (_, _, s), v in stats.items() if s == "accepted"),
              "distribution": [{"source": s, "state_type": k, "status": t, "count": n}
                               for (s, k, t), n in sorted(stats.items())],
              "file_sha256": {p.name: digest(p) for p in (journal, full)},
              "limits": "Separate Author/Critic requests are not proof of semantic correctness. No tokenizer, training split, mixing, or live tool execution."}
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv=None):
    import argparse
    from environment.authoring.clients import review_clients
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--api-base", default="http://127.0.0.1:8807/v1")
    parser.add_argument("--author-model", default="local-qwen3.5-9b")
    parser.add_argument("--critic-model", default=None)
    parser.add_argument("--critic-api-base", default=None)
    parser.add_argument("--api-key-env", default=None)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--max-revisions", type=int, default=2)
    parser.add_argument("--limit-per-state", type=int)
    args = parser.parse_args(argv)
    author, critic = review_clients(
        api_base=args.api_base, author_model=args.author_model,
        critic_api_base=args.critic_api_base, critic_model=args.critic_model,
        api_key_env=args.api_key_env, author_max_tokens=1200, critic_max_tokens=800,
    )
    report = run(args.input_dir, args.output_dir, author=author, critic=critic,
                 author_model=args.author_model,
                 critic_model=args.critic_model or args.author_model,
                 workers=args.workers, max_revisions=args.max_revisions,
                 limit_per_state=args.limit_per_state)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
