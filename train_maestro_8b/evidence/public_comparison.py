"""Conservative comparisons of the *delivered* text, not Oracle products.

A projected output is not evidence that a hidden filter or join was correct.
A process statement is a reported claim, not independently verified truth.
"""
from __future__ import annotations

import json
import re

from environment.untrusted.inspection.joint_evidence import public_rows
from environment.untrusted.inspection.visible_claim_extraction import extract_visible_claims

_ID = r"(?:Dossier|Case|ENT|PRJ|EVT|OBS|KEY1|KEY2|MK|REG)-[A-Za-z0-9-]+"
_CASE = r"(?:Dossier|Case)-[A-Za-z0-9-]+"
_UNCERTAIN = re.compile(r"\b(?:possibly|perhaps|uncertain|sample of|preview|not all|incomplete|except|excluding|rather than|instead of|no matching|not retrieved)\b|\.{3}|…", re.I)


def finish(report):
    return report.get("finish_result") or {}


def dump(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def literal(value):
    return r"(?<![\w.-])" + re.escape(str(value)) + r"(?![\w-]|\.\d)"


def result_projection(report, fields):
    """A complete, explicitly delivered projection, or None.

    Accept the existing public row parser and a closed natural case list.
    Never extract every identifier from arbitrary prose or task instructions.
    """
    if finish(report).get("status") != "done":
        return None
    raw = finish(report).get("result")
    if not isinstance(raw, str) or not raw.strip():
        return None
    rows = public_rows(report, fields)
    if rows is None and list(fields) == ["case_id"]:
        text = raw.strip().removesuffix(".")
        if _UNCERTAIN.search(text):
            return None
        # A counted introduction must explicitly designate the returned list.
        match = re.fullmatch(
            r"(?:The )?(\d+|one|two|three|four|five|six|seven|eight|nine|ten) "
            r"(?:[A-Za-z -]{0,55} )?(?:dossiers|cases|case identifiers|case ids)"
            r"[^:\n]{0,180}:\s*(.+)", text, re.I)
        if match:
            words = "zero one two three four five six seven eight nine ten".split()
            token = match[1].casefold()
            n = int(token) if token.isdigit() else words.index(token)
            body = re.sub(r",?\s+\band\b\s+", ", ", match[2], flags=re.I)
            ids = [v.strip() for v in re.split(r"[,;]", body)]
            if len(ids) == n and len(set(ids)) == n and all(re.fullmatch(_CASE, x) for x in ids):
                rows = [{"case_id": x} for x in ids]
    if not rows or any(set(row) != set(fields) or any(v is None for v in row.values()) for row in rows):
        return None
    # Restrict answer size; the projection remains exact, not a sample.
    normalized = sorted((dump(row) for row in rows))
    if len(normalized) != len(set(normalized)) or len(dump(rows)) > 1400:
        return None
    return [json.loads(row) for row in normalized]


def returned_statement(report, fields):
    rows = result_projection(report, fields)
    if rows is None:
        return None, None
    if len(fields) == 1:
        field = fields[0]
        values = [row[field] for row in rows]
        return "The delivered Result reports " + field.replace("_", " ") + ": " + dump(values) + ".", rows
    return "The delivered Result reports " + dump(rows) + ".", rows


def clean_summary_statement(report):
    """A short literal description, without inferring completeness/correctness."""
    summary = finish(report).get("summary") or ""
    if not isinstance(summary, str) or not summary.strip():
        return None
    sentence = re.split(r"(?<=\.)\s+(?=[A-Z])", summary.strip(), maxsplit=1)[0]
    if len(sentence) > 420:
        return None
    return "The Summary states: " + dump(sentence) + "."


def consistent_identifier_summary(report, fields):
    """Only a closed delivered case list and an explicit summary of returned IDs."""
    if list(fields) != ["case_id"]:
        return None
    rows = result_projection(report, fields)
    summary = finish(report).get("summary") or ""
    if not rows or not isinstance(summary, str) or _UNCERTAIN.search(summary) or re.search(r"\b(?:not|no|never|excluded|rejected)\b", summary, re.I):
        return None
    if not re.search(r"\b(?:identified|returned|matching|matched|records|result|dossiers)\b", summary, re.I):
        return None
    values = {r["case_id"].casefold() for r in rows}
    mentioned = {m.casefold() for m in re.findall(_CASE, summary, re.I)}
    # A positive comparison requires literal same IDs in both surfaces.
    if mentioned and mentioned == values:
        return "The Result and Summary name the same returned case identifiers: " + dump([r["case_id"] for r in rows]) + "."
    return None



def typed_summary_agreement(report, task, conflict):
    """Require same subject, field and visible scope on both surfaces."""
    field = conflict.get("field")
    subject = conflict.get("subject")
    if not isinstance(field, str) or not isinstance(subject, str):
        return None
    sources = task.get("source_ids", [])
    nodes, _ = extract_visible_claims(report, output_fields=task["outputs"]["typed_relation"],
                                      source_id=sources[0] if len(sources) == 1 else None)
    groups = {}
    for node in nodes:
        if node.get("attribute") != field or node.get("value") is None:
            continue
        name = node.get("subject")
        if not isinstance(name, str) or name.casefold() != subject.casefold():
            continue
        surface = node.get("surface")
        if surface not in ("result", "summary"):
            continue
        key = (name, dump(node.get("valid_scope")))
        groups.setdefault(key, {"result": set(), "summary": set()})[surface].add(dump(node["value"]))
    # Do not select the first value from ambiguous scope or competing claims.
    if len(groups) != 1:
        return None
    (name, _), values = next(iter(groups.items()))
    if len(values["result"]) != 1 or values["result"] != values["summary"]:
        return None
    return (f"For {name}, the Result and Summary both report {field.replace('_', ' ')} = "
            + next(iter(values["result"])) + ". Their reported values agree on this field.")


def reported_lookup_key(report, incoming):
    """Recognize a returned-record association in Result/Summary.

    An instruction, a trace of issuing a query, or an isolated mention of the
    upstream key cannot establish the identity of a returned record.
    """
    f = finish(report)
    if f.get("status") != "done":
        return set()
    texts = [f.get("result") or "", f.get("summary") or ""]
    if any(not isinstance(t, str) for t in texts):
        return set()
    if any(_UNCERTAIN.search(t) or re.search(r"\b(?:but|however|supersedes|wrong|different|not|no|never|unmatched)\b", t, re.I) for t in texts):
        return set()
    # Competing identifiers with the same prefix must not be hidden by
    # searching only for the expected key.
    prefix = re.match(r"([A-Za-z0-9]+)-", incoming)
    candidates = {incoming}
    if prefix:
        candidates.update(v for t in texts for v in re.findall(_ID, t, re.I)
                          if v.split("-", 1)[0].casefold() == prefix[1].casefold())
    found = set()
    for value in candidates:
        token = r"['\"]?" + literal(value) + r"['\"]?"
        identity = r"(?:(?:entity|location|project|case|dossier|key|identifier|id)\s+){0,2}"
        patterns = [
            # "retrieved ... record for entity X", "records for X are ..."
            r"\b(?:records?|observations?|entries)\s+(?:for|from|linked to|associated with)\s+" + identity + token,
            r"\b(?:resolved|matched|linked)\s+(?:the\s+)?" + identity + token + r"\s+to\b",
            r"\b(?:returned|retrieved|identified|found)\s+(?:the\s+)?(?:complete set of\s+)?(?:[A-Za-z0-9 -]{0,40}\s+)?(?:records?|observations?|entries)\s+(?:for|from)\s+" + identity + token,
        ]
        if any(re.search(p, t, re.I) for t in texts for p in patterns):
            found.add(value)
    # Case variations are not separate keys. Preserve the visible spelling.
    if len({v.casefold() for v in found}) != 1:
        return set()
    return {next(iter(sorted(found)))}


def claimed_filter_process(report, field, predicates):
    """Quote an explicit *claimed* filter step, not an observed field value."""
    work = [finish(report).get("summary") or "", report.get("trace_summary") or ""]
    clauses = []
    field_alias = field.replace("_", " ")
    for text in work:
        if not isinstance(text, str):
            continue
        for clause in re.split(r"\n|(?<=\.)\s+(?=[A-Z])", text):
            if len(clause) > 420 or _UNCERTAIN.search(clause):
                continue
            if not re.search(r"\b(?:filter(?:ed|ing)?|retain(?:ed|ing)?|match(?:ed|ing)?|select(?:ed|ing)?)\b", clause, re.I):
                continue
            if not re.search(literal(field_alias), clause.replace("_", " "), re.I) and not (
                    field == "event_status" and re.search(r"\bstatus\b", clause, re.I)):
                continue
            if any(re.search(literal(limit), clause, re.I) for _, limit in predicates):
                clauses.append(clause.strip(" -"))
    if not clauses:
        return None
    return ("The report describes the filter step: " + dump(clauses[0]) +
            ". A stated filter procedure is not independent verification of each retained record's field value.")
