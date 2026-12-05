"""Shared pre-selection supervision readiness; not final training admission."""
from collections import Counter, defaultdict

from environment.supervision.action_contract import REVIEWED_MODES


def supervision_issue(decision, thinking, supervision):
    """Return the first exclusion reason for a reviewed Thinking target."""
    if decision.get("generation_mode") not in REVIEWED_MODES:
        return "nonreviewed_action"
    if supervision.get("eligible_by_deterministic_checks") is not True:
        return "deterministic_checks"
    if thinking.get("status") != "constructed":
        return "thinking_requires_review"
    return None


def supervision_readiness(decisions, thinking, supervision):
    """Summarize the audited rows, not an assumed SFT or GRPO sample pool."""
    def index(rows):
        result = {}
        for row in rows:
            did = row["decision_id"]
            if did in result:
                raise ValueError("duplicate_readiness_decision:" + did)
            result[did] = row
        return result

    ds, ts, ss = map(index, (decisions, thinking, supervision))
    if set(ds) != set(ts) or set(ds) != set(ss):
        raise ValueError("readiness_decision_coverage_mismatch")
    counts = defaultdict(Counter)
    actions = defaultdict(lambda: defaultdict(Counter))
    reasons = defaultdict(Counter)
    for did, decision in ds.items():
        source = decision["source"]
        action = decision["reference_action"]["action"]
        t, s = ts[did], ss[did]
        if any(row.get("source") != source or row.get("scene_id") != decision["scene_id"] for row in (t, s)):
            raise ValueError("readiness_decision_identity_mismatch:" + did)
        status = t["status"]
        if status not in {"constructed", "requires_review"} or type(s.get("eligible_by_deterministic_checks")) is not bool:
            raise ValueError("readiness_invalid_supervision_status:" + did)
        counts[source]["decisions"] += 1
        counts[source]["reviewed_actions"] += decision["generation_mode"] in REVIEWED_MODES
        counts[source]["thinking_constructed"] += status == "constructed"
        counts[source]["deterministically_eligible"] += s["eligible_by_deterministic_checks"]
        ready = supervision_issue(decision, t, s) is None
        counts[source]["reviewed_thinking_eligible"] += ready
        actions[source][action]["decisions"] += 1
        actions[source][action]["reviewed_thinking_eligible"] += ready
        if status == "requires_review":
            reasons[source][t["reason"]] += 1

    result = {}
    for source, values in sorted(counts.items()):
        total = values["decisions"]
        complete = actions[source].get("complete", {}).get("decisions", 0)
        result[source] = {
            **dict(values),
            "completion_fraction": complete / total,
            "reviewed_thinking_eligible_fraction": values["reviewed_thinking_eligible"] / total,
            "actions": {action: dict(value) for action, value in sorted(actions[source].items())},
            "thinking_review_reasons": dict(sorted(reasons[source].items())),
        }
    return result
