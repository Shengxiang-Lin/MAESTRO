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
from .thinking_context import STATE_GUIDANCE, SHARED_SCOPE, public_claim_index, unknown_identifiers, visible_sections

AUTHOR_SYSTEM = """Write a concise natural-language decision analysis in the
Main Agent's own voice, before executing the next action. Explain the actual
goal, relevant evidence or first-round constraints, and why the current
choice advances the task. Use the question and received reports as sole
factual evidence. Do not copy action reasoning verbatim, insert JSON actions,
headings, or mention supervision, the supplied action or editorial feedback.
If unable to ground the analysis, return an empty string. Return exactly
one JSON object with a single string field: thinking.
Any editorial constraints concern a draft only; they are NOT user feedback,
task history, prior attempts, observations, or evidence. Write a fresh
standalone analysis and never discuss the revision process.
""" + SHARED_SCOPE

CRITIC_SYSTEM = """Evaluate ONLY the candidate analysis for grounding and
alignment with the current frozen action. Check facts against the actual
question and reports, not the reference action or any parser hint.
Do not treat earlier status done as verified truth. Evaluate the specific
current step rather than replacing it with your preferred plan.
If rejecting, cite the exact offending substring of the analysis and a
verbatim relevant quote from the actual question or history; for an
omission cite a nearby candidate sentence and the omitted public requirement.
An unsupported claim may use a relevant passage rather than a nonexistent
contradicting quote. Reject if a substantive claim is unsupported, a relevant
constraint is omitted, or the rationale motivates a different action.
Do not fabricate history or facts in your review. Return exactly:
{"verdict":"pass" or "reject","grounded":true or false,
"action_aligned":true or false,"issues":[{"type":"unsupported_claim" or
"incorrect_evidence_relation" or "omitted_requirement" or
"action_misalignment" or "process_leak","thinking_excerpt":"verbatim substring",
"public_excerpt":"verbatim relevant question/history substring"}]}.
A pass requires both booleans true and an empty issues array. A rejection
requires at least one issue with literal excerpts. Do not ask for a change
to the frozen action. Evaluate only what the candidate actually says.
""" + SHARED_SCOPE

_BAD = re.compile(
    r"</?think>|<\|[^>]*\|>|\b(?:gold answer|oracle|teacher-only|fault injection|"
    r"reference action|private state|macro graph|supplied (?:next )?action|"
    r"provided next action|frozen action|(?:previous|prior|earlier|last|editorial) "
    r"(?:review|critique|critic|draft|feedback claiming|feedback noted)|"
    r"review feedback|critic feedback|author feedback|proposed analysis|"
    r"revision process|simulat(?:ed|ion) (?:environment|output|history) error)\b", re.I)
_INITIAL_PAST = re.compile(
    r"\b(?:previous|prior|earlier|last)\s+(?:attempt|round|subtask|execution|plan)"
    r"[^.!?;\n]{0,60}\b(?:failed|returned|rejected|retrieved|confirmed|completed|"
    r"incorrectly|hallucinated|was wrong)\b", re.I)

ISSUE_GUIDANCE = {
    "unsupported_claim": "Remove or qualify unsupported factual assertions; rely on the actual question and returned reports.",
    "incorrect_evidence_relation": "Recheck exact subject, attribute, scope, key and values against the original reports.",
    "omitted_requirement": "Explain the relevant omitted requirement and its conditional relationship to this step, not a future result.",
    "action_misalignment": "Explain why the actual current dispatch or completion follows; do not replace its parameters.",
    "process_leak": "Write as an executing investigator; omit all references to drafting, review or supplied actions.",
}
AUTHOR_SCHEMA = {"type": "object", "properties": {"thinking": {"type": "string"}},
                 "required": ["thinking"], "additionalProperties": False}
CRITIC_SCHEMA = {
    "type": "object", "properties": {
        "verdict": {"type": "string", "enum": ["pass", "reject"]},
        "grounded": {"type": "boolean"}, "action_aligned": {"type": "boolean"},
        "issues": {"type": "array", "items": {"type": "object", "properties": {
            "type": {"type": "string", "enum": list(ISSUE_GUIDANCE)},
            "thinking_excerpt": {"type": "string"}, "public_excerpt": {"type": "string"},
        }, "required": ["type", "thinking_excerpt", "public_excerpt"],
            "additionalProperties": False}},
    }, "required": ["verdict", "grounded", "action_aligned", "issues"],
    "additionalProperties": False,
}

def _hash_json(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                             separators=(",", ":")).encode()).hexdigest()


def _normalized(text):
    return " ".join(text.casefold().split())


def thinking_issues(thinking, action, *, row=None):
    if not isinstance(thinking, str) or not 20 <= len(thinking.strip()) <= 2400:
        return ["invalid_thinking_length"]
    if _BAD.search(thinking):
        return ["thinking_control_or_private_language"]
    if _normalized(thinking) == _normalized(action["reasoning"]):
        return ["copied_action_reasoning"]
    if re.search(r'"(?:action|params)"\s*:', thinking):
        return ["thinking_contains_action_json"]
    if row is not None:
        if row["state_type"] == "initial_planning" and _INITIAL_PAST.search(thinking):
            return ["invented_initial_planning_history"]
        if unknown_identifiers(thinking, row["prompt"]):
            return ["thinking_unknown_public_identifier"]
    return []


def _review_status(review, thinking, prompt):
    """Literal anchors are necessary, not sufficient, for a valid rejection."""
    if not isinstance(review, dict) or set(review) != {
            "verdict", "grounded", "action_aligned", "issues"}:
        return "invalid"
    if type(review["grounded"]) is not bool or type(review["action_aligned"]) is not bool:
        return "invalid"
    issues = review["issues"]
    if not isinstance(issues, list):
        return "invalid"
    if review["verdict"] == "pass":
        return "pass" if review["grounded"] and review["action_aligned"] and not issues else "invalid"
    if review["verdict"] != "reject" or not issues:
        return "invalid"
    question, history, _ = visible_sections(prompt)
    for issue in issues:
        if (not isinstance(issue, dict) or set(issue) != {
                "type", "thinking_excerpt", "public_excerpt"} or
                issue["type"] not in ISSUE_GUIDANCE):
            return "invalid"
        draft, public = issue["thinking_excerpt"], issue["public_excerpt"]
        if (not isinstance(draft, str) or len(draft.strip()) < 8 or draft not in thinking
                or not isinstance(public, str) or len(public.strip()) < 8
                or not (public in question or public in history)):
            return "invalid"
    return "reject"


def _backend_diagnostic(exc):
    """Keep bounded safe metadata; do not persist endpoint errors or raw bodies."""
    details = getattr(exc, "diagnostic", None)
    details = details if isinstance(details, dict) else {}
    usage = details.get("usage")
    return {
        "error_type": type(exc).__name__,
        "finish_reason": details.get("finish_reason") if details.get("finish_reason") in {
            "stop", "length", "content_filter", "tool_calls"} else None,
        "usage": {k: usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")
                  if isinstance(usage, dict) and type(usage.get(k)) is int},
    }


def author_one(row, author, critic, *, max_revisions=2):
    base = {
        "schema": SCHEMA, "decision_id": row["decision_id"],
        "scene_id": row["scene_id"], "source": row["source"],
        "state_type": row["state_type"],
        "input_sha256": _hash_json([row["prompt"], row["reference_action"]]),
    }
    if not row["eligible_by_deterministic_checks"]:
        return {**base, "status": "skipped_reference_review", "attempts": 0, "attempt_log": []}
    guidance = STATE_GUIDANCE[row["state_type"]]
    # No label/reward/Scene/fault metadata crosses this boundary. The
    # state-specific instruction is guidance, not proof of an anomaly.
    public = {"public_prompt": row["prompt"], "next_action": row["reference_action"],
              "public_claim_index": public_claim_index(row["prompt"])}
    history = []
    editorial = []
    for attempt in range(1, max_revisions + 2):
        item = {"attempt": attempt}
        history.append(item)
        try:
            draft = author.complete_json(AUTHOR_SYSTEM + "\n" + guidance, json.dumps({
                **public, "editorial_constraints_not_task_history": editorial,
            }, ensure_ascii=False), response_schema=AUTHOR_SCHEMA)
        except Exception as exc:
            item.update(stage="author_backend", backend=_backend_diagnostic(exc))
            editorial = ["Return exactly the required JSON object and a grounded analysis."]
            continue
        thinking = (draft.get("thinking") if isinstance(draft, dict)
                    and set(draft) == {"thinking"} else None)
        # Store actual draft (if available), not raw malformed backend body.
        item["thinking"] = thinking
        issues = thinking_issues(thinking, row["reference_action"], row=row)
        if issues:
            item.update(stage="guard", guard_issues=issues)
            editorial = ["Write a fresh standalone analysis from the question and public history. "
                         "Do not invent identifiers or history, copy the action explanation, "
                         "mention editorial feedback, or output action JSON. Keep it concise."]
            continue
        thinking = thinking.strip()
        item["reviews"] = []
        status = "invalid"
        for review_attempt in range(2):
            try:
                # Second independent review only if the first is malformed or
                # lacks literal support. No first review is passed to it.
                review = critic.complete_json(
                    CRITIC_SYSTEM + "\n" + guidance + (
                        "\nCheck every excerpt is verbatim before returning your verdict."
                        if review_attempt else ""),
                    json.dumps({**public, "proposed_thinking": thinking}, ensure_ascii=False),
                    response_schema=CRITIC_SCHEMA)
            except Exception as exc:
                item["reviews"].append({"status": "backend_error", "backend": _backend_diagnostic(exc)})
                continue
            status = _review_status(review, thinking, row["prompt"])
            item["reviews"].append({"status": status, "review": review})
            if status in {"pass", "reject"}:
                break
        if status == "pass":
            item["stage"] = "accepted"
            return {**base, "status": "accepted", "attempts": attempt,
                    "thinking": thinking, "review": review, "attempt_log": history}
        item["stage"] = "critic_reject" if status == "reject" else "critic_invalid_or_backend"
        # Never send the Critic's invented narrative back as task facts.
        # Only fixed instructions by validated issue type; no draft quotes,
        # alternate actions, or public excerpts in the revision payload.
        editorial = (list(dict.fromkeys(ISSUE_GUIDANCE[x["type"]] for x in review["issues"]))
                     if status == "reject" else [
                         "Check the original question and exact returned reports before writing a fresh analysis."])
    return {**base, "status": "rejected", "attempts": max_revisions + 1,
            "review_feedback": [item["stage"] for item in history],
            "attempt_log": history}


def run(root, output, *, author, critic, author_model, critic_model,
        workers=10, max_revisions=2, limit_per_state=None,
        author_max_tokens=2800, critic_max_tokens=1200):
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
        "prompt_contract_sha256": _hash_json([AUTHOR_SYSTEM, CRITIC_SYSTEM, STATE_GUIDANCE, AUTHOR_SCHEMA, CRITIC_SCHEMA, ISSUE_GUIDANCE]),
        "code_sha256": {name: digest(Path(__file__).with_name(name)) for name in ("decision_thinking.py", "thinking_context.py")},
        "author_max_tokens": author_max_tokens, "critic_max_tokens": critic_max_tokens,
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
                item.get("thinking"), row["reference_action"], row=row):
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
    stages = Counter((item["state_type"], attempt["stage"])
                     for item in done.values() for attempt in item.get("attempt_log", []))
    review_counts = Counter(review["status"] for item in done.values()
                            for attempt in item.get("attempt_log", [])
                            for review in attempt.get("reviews", []))
    report = {"schema": SCHEMA, "selected": len(selected),
              "attempt_stage_distribution": [{"state_type": k, "stage": s, "count": n}
                                             for (k, s), n in sorted(stages.items())],
              "critic_review_statuses": dict(review_counts),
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
    parser.add_argument("--author-max-tokens", type=int, default=2800)
    parser.add_argument("--critic-max-tokens", type=int, default=1200)
    args = parser.parse_args(argv)
    author, critic = review_clients(
        api_base=args.api_base, author_model=args.author_model,
        critic_api_base=args.critic_api_base, critic_model=args.critic_model,
        api_key_env=args.api_key_env, author_max_tokens=args.author_max_tokens,
        critic_max_tokens=args.critic_max_tokens,
    )
    report = run(args.input_dir, args.output_dir, author=author, critic=critic,
                 author_model=args.author_model,
                 critic_model=args.critic_model or args.author_model,
                 workers=args.workers, max_revisions=args.max_revisions,
                 limit_per_state=args.limit_per_state, author_max_tokens=args.author_max_tokens,
                 critic_max_tokens=args.critic_max_tokens)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
