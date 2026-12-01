"""Shared Thinking contract and grounding in exact Main-visible reports."""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import json
import re

from environment.evidence_intervention.inspection.visible_claim_extraction import extract_visible_claims
from environment.evidence_intervention.orchestration.action_binding import _mentions
from environment.identifiers import unknown_public_identifiers

SCHEMA = "maestro.structured_decision_analysis"
OPERATION = {
    "verify_conflicting_evidence": "Verify disputed evidence",
    "retry_missing_evidence": "Retry missing evidence",
    "complete_partial_evidence": "Complete partial evidence",
    "refresh_dependent_evidence": "Refresh dependent evidence",
    "recheck_prior_evidence": "Recheck earlier evidence",
    "retrieve_required_evidence": "Retrieve required evidence",
    "derive_from_returned_evidence": "Derive from returned evidence",
}
REPAIR = set(OPERATION) - {"retrieve_required_evidence", "derive_from_returned_evidence"}
_PRIVATE = re.compile(r"</?think>|<\|[^>]*\|>|\b(?:oracle|gold answer|ground truth label|teacher-only|fault injection|private state|macro graph|work_[A-Za-z0-9_]+|reference action|supplied (?:next )?action|critic feedback|review feedback|previous review|previous draft)\b", re.I)
_ATTEMPT = re.compile(r"(?m)^\[Attempt (\d+)\]\s+.*$")
_SLOT = re.compile(r"(?m)^  \[(\d+)\]\s+\S+\s+([A-Za-z_?]+)\s+\| Model:.*$")
_FIELD = re.compile(r"(?m)^ *[├└]─ (Task|Result|Summary|Trace summary):[ \t]*")
_TYPED = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")
_HISTORY_START = "==== SUBTASK HISTORY ===="
_HISTORY_END = "==== AVAILABLE TOOLS (for SubAgents) ===="
_QUESTION_START = "==== QUESTION ===="


def _hash_json(value):
    # Preserve the previous Pilot's deterministic selection order.
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                             separators=(",", ":")).encode()).hexdigest()


def _index(rows, key):
    out = {}
    for row in rows:
        k = key(row)
        if k in out:
            raise ValueError("duplicate_structured_analysis_identity")
        out[k] = row
    return out


def public_sections(prompt):
    text = prompt[0]["content"]
    if not all(marker in text for marker in (_QUESTION_START, _HISTORY_START, _HISTORY_END)):
        raise ValueError("unsupported_public_prompt_format")
    _, rest = text.split(_QUESTION_START, 1)
    question, rest = rest.split(_HISTORY_START, 1)
    history = rest.split(_HISTORY_END, 1)[0]
    return question.strip(), history.strip()


def public_reports(history):
    """Recover round/slot and exact Task/Result/Summary strings, no private IDs."""
    attempts = list(_ATTEMPT.finditer(history))
    reports = []
    for i, batch in enumerate(attempts):
        body = history[batch.end():attempts[i + 1].start() if i + 1 < len(attempts) else len(history)]
        body = body.split("\n---\nSummary:", 1)[0]
        slots = list(_SLOT.finditer(body))
        for j, slot in enumerate(slots):
            text = body[slot.end():slots[j+1].start() if j+1 < len(slots) else len(body)]
            marks = list(_FIELD.finditer(text))
            fields = {m[1]: text[m.end():marks[k+1].start() if k+1 < len(marks) else len(text)].strip()
                      for k, m in enumerate(marks)}
            result = fields.get("Result", "")
            if result.startswith('"') and result.endswith('"'):
                result = result[1:-1]
            reports.append({"round": int(batch[1]), "slot": int(slot[1]),
                            "status": slot[2], "task": fields.get("Task", ""),
                            "result": result, "summary": fields.get("Summary", "")})
    return reports


def _claim_key(c):
    return (c["subject"], c["attribute"], c["valid_scope"],
            type(c["value"]).__name__, repr(c["value"]), c["surface"])


def anchor_claims(snapshot, reports, decision_round):
    """Re-extract on the exact public slot and match frozen claim nodes.

    Private source/field names may guide the parser but are never emitted
    unless the parser finds the same claim in the actual earlier report.
    Ambiguous slot matches abstain. No private lineage/Gold labels copied.
    """
    nodes = (snapshot or {}).get("claim_nodes", [])
    by_round = defaultdict(list)
    for node in nodes:
        if not 1 <= node["observed_in_round"] < decision_round:
            raise ValueError("structured_analysis_future_claim")
        by_round[node["observed_in_round"]].append(node)
    slots = defaultdict(list)
    for report in reports:
        rnd = report["round"]
        if not 1 <= rnd < decision_round:
            raise ValueError("structured_analysis_future_report")
        candidates = by_round[rnd]
        if not candidates:
            continue
        fields = sorted({c["attribute"] for c in candidates} |
                        set(_TYPED.findall(report["task"])))
        sources = sorted({c["source_id"] for c in candidates
                          if c.get("source_id") and _mentions(report["task"], c["source_id"])})
        source = sources[0] if len(sources) == 1 else None
        claims, _ = extract_visible_claims(
            {"finish_result": {"status": report["status"], "result": report["result"],
                               "summary": report["summary"]}},
            output_fields=fields, source_id=source,
        )
        for c in claims:
            slots[(rnd, _claim_key(c))].append((report, c))
    anchored = {}
    for node in nodes:
        matches = slots.get((node["observed_in_round"], _claim_key(node)), [])
        if len(matches) != 1:
            continue
        report, claim = matches[0]
        # A source-scoped subject is only meaningful when its source
        # is explicitly named in this actual returned assignment.
        if claim["subject"].startswith("source:") and not _mentions(
                report["task"], claim["subject"].removeprefix("source:")):
            continue
        anchored[node["claim_id"]] = {
            "report": report, "claim": claim, "task_id": node["report_task_id"],
        }
    return anchored


def _location(item):
    report, claim = item["report"], item["claim"]
    record = f", record {claim['record_index']}" if claim.get("record_index") else ""
    return f"Round {report['round']}, report {report['slot']}{record} {claim['surface']}"


def _literal(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _claim_line(item):
    claim = item["claim"]
    if claim["attribute"] == "identifier_present" and claim["value"] is True:
        content = "candidate identifier " + claim["subject"]
    else:
        content = (claim["subject"] + " / " + claim["attribute"]
                   + " = " + _literal(claim["value"]))
    return "- " + _location(item) + " reports " + content + "."


def _order(item):
    return (-item["report"]["round"], item["report"]["slot"],
            _claim_key(item["claim"]))


def _safe(text, public):
    if _PRIVATE.search(text):
        return False
    return not unknown_public_identifiers(text, public)


def _report_key(report):
    return report["round"], report["slot"]


def _report_name(report):
    return f"Round {report['round']}, report {report['slot']}"


def _by_task(anchored):
    """Only map a task to a slot when its independently anchored claims agree."""
    groups = defaultdict(dict)
    for item in anchored.values():
        report = item["report"]
        groups[item["task_id"]][_report_key(report)] = report
    return {tid: next(iter(group.values())) for tid, group in groups.items()
            if len(group) == 1}
