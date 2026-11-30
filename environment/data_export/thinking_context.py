"""Teacher-only analysis of the exact public O1 surface.

Do not read Scene, reward-state, Gold, hidden fault types or future results.
The original prompt remains authoritative. Parsed claims are observations,
not verdicts of truth; missing parser coverage is not missing evidence.
"""
from __future__ import annotations

import re

from environment.untrusted.inspection.visible_claim_extraction import extract_visible_claims

STATE_GUIDANCE = {
    "initial_planning": (
        "Plan prospectively from the user question and provided observations. "
        "No Sub-Agent return exists yet. Distinguish supplied clue values from "
        "unqueried sources. Explain independent first-round work and conditional "
        "later matching; retrieving an entire metric table can precede identity "
        "resolution, whereas selecting the target row requires its key. A single "
        "Sub-Agent may filter/join its own sources sequentially."
    ),
    "normal_progression": (
        "Identify the concrete returned handoff(s) relevant to the current "
        "dispatch, the next unmet requirement and how this dispatch advances it. "
        "Do not demand the entire downstream chain in the current round. "
        "Separate already delivered values from later selections or derivations."
    ),
    "untrusted_decision": (
        "Assess whether actual visible reports support, omit or disagree on "
        "required facts. Compare same subject/attribute/scope, query key, "
        "constraint or operation inputs; do not presume an anomaly merely from "
        "the action. Explain why the specific visible issue matters, which "
        "dependent work must wait, and which selected independent work may "
        "continue. Preserve unrelated usable results; do not assert an "
        "unverified correction or require a new search for local derivation."
    ),
    "completion": (
        "Connect all requested outputs to the relevant returned findings or "
        "explicit valid derivations, including constraints and matching keys. "
        "A reviewed final answer is not itself evidence. A supported delivered "
        "calculation can be used without redundantly redoing every operation, "
        "but unresolved contradictions must not be dismissed."
    ),
}

SHARED_SCOPE = """Interpret the public task as a hierarchical investigation.
The initial reference card describes observations already supplied by the user,
not attached raw media or retrieved Sub-Agent results. Workspace names denote
available sources; browse mode does not imply a particular tool. Source
schemas may be requested by an assignment without asserting that its result
has already been returned. A full-table retrieval is independent of a later
target-row selection. Operations inside one Sub-Agent may depend on each other;
only different slots of a concurrent batch must be independent.
The current action is one step, not an obligation to finish the entire question.
Result, Summary and Trace summary are all reported assertions, not inherently
trusted truth. Do not discard a disagreement merely because one field is a
summary, a report says done, or sources are distinct. Compare same subject,
attribute and scope; complementary fields are not contradictions. Verification
of a relevant discrepancy is legitimate even if no explicit error flag exists.
Distinguish a planned operation from its completed result, and never prefer
another action merely because it could also be legal. The action is frozen,
not a factual witness. Reject genuinely unsupported claims or an analysis
that fails to justify it; do not assume the action is correct."""

_ATTEMPT = re.compile(r"(?m)^\[Attempt (\d+)\]\s+.*$")
_SLOT = re.compile(r"(?m)^  \[(\d+)\]\s+\S+\s+([A-Za-z_?]+)\s+\| Model:.*$")
_FIELD = re.compile(r"(?m)^ *[├└]─ (Task|Result|Summary|Trace summary):[ \t]*")
_TYPED = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")
_ID = re.compile(r"\b(?:Dossier|PRJ|ENT|EVT|OBS|Case|Entry|MK|RK|KEY[12])-[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*\b|\broute:[A-Za-z0-9]+\b", re.I)


def visible_sections(prompt):
    """Only actual question and history are factual evidence, not examples."""
    text = prompt[0]["content"]
    question_marker = "==== QUESTION ===="
    history_marker = "==== SUBTASK HISTORY ===="
    end_marker = "==== AVAILABLE TOOLS (for SubAgents) ===="
    if not all(marker in text for marker in (question_marker, history_marker, end_marker)):
        return text, "", False
    _, rest = text.split(question_marker, 1)
    question, rest = rest.split(history_marker, 1)
    history = rest.split(end_marker, 1)[0]
    return question.strip(), history.strip(), True


def public_claim_index(prompt):
    """Index literal report assertions with round/slot provenance.

    Parse the exact O1 history; extract_visible_claims is conservative and
    may abstain on natural prose. Field hints come only from that public
    slot, not from a hidden schema. Never infer a cross-source conflict
    from a common value/field alone. Raw prompt still contains every report.
    """
    question, history, recognized = visible_sections(prompt)
    reports = []
    attempts = list(_ATTEMPT.finditer(history))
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
            summary = fields.get("Summary", "")
            hints = sorted(set(_TYPED.findall(fields.get("Task", "") + "\n" + result + "\n" + summary)))
            claims, meta = extract_visible_claims({
                "finish_result": {"status": slot[2], "result": result, "summary": summary},
            }, output_fields=hints, source_id=None)
            reports.append({
                "attempt": int(batch[1]), "slot": int(slot[1]),
                "reported_status": slot[2], "has_result": bool(result and result != "(no result)"),
                "parsed_claim_count": len(claims),
                "claim_parse_mode": meta["parse_mode"],
                "claims": [{key: c[key] for key in ("subject", "attribute", "value", "surface")}
                           for c in claims[:12]],
                "claims_truncated": len(claims) > 12,
            })
    # Bound duplication of long histories. Full text remains authoritative.
    return {"recognized_history_format": recognized,
            "no_subtasks_returned": recognized and history == "No subtasks completed yet.",
            "report_count_indexed": len(reports), "recent_reports": reports[-8:],
            "limits": "Partial index of reported claims only; consult full history. Unparsed or omitted claims do not establish absence, truth, or contradiction."}


def unknown_identifiers(thinking, prompt):
    question, history, recognized = visible_sections(prompt)
    if not recognized:
        return []
    visible = {m.group().casefold() for m in _ID.finditer(question + "\n" + history)}
    return sorted({m.group() for m in _ID.finditer(thinking) if m.group().casefold() not in visible})
