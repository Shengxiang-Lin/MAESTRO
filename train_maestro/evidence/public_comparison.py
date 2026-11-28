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


_COUNT_WORDS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
_COUNT_TOKEN = r"(?:\d+|" + "|".join(_COUNT_WORDS) + r")"
_OBS_FIELDS = {"entity_final", "observation_id", "observation_year"}


def count_token(value):
    value = value.casefold()
    return int(value) if value.isdigit() else _COUNT_WORDS.index(value)


def closed_items(body):
    """Consume a whole comma/semicolon/bulleted list, not an ID search."""
    body = re.sub(r",?\s+\band\b\s+", ", ", body.strip(), flags=re.I)
    parts = re.split(r"[,;\n]+", body)
    return [re.sub(r"^\s*(?:[-*]\s+|\d+\.\s+)", "", p).strip()
            for p in parts if p.strip()]


def natural_case_rows(text):
    if _UNCERTAIN.search(text) or re.search(r"\b(?:not|never|excluded|rejected|examples?|such as)\b", text, re.I):
        return None
    match = re.fullmatch(
        r"(?:The )?(" + _COUNT_TOKEN + r") "
        r"(?:[A-Za-z -]{0,55} )?(?:dossiers|dossier identifiers|dossier ids|cases|case identifiers|case ids)"
        r"[^:\n]{0,180}:\s*(.+)", text, re.I | re.S)
    if match:
        n = count_token(match[1])
        items = closed_items(match[2])
    else:
        n = None
        items = closed_items(text)
    if not items or (n is not None and n != len(items)):
        return None
    if not all(re.fullmatch(_CASE, item, re.I) for item in items):
        return None
    if len({item.casefold() for item in items}) != len(items):
        return None
    return [{"case_id": item} for item in items]


def observation_rows(text):
    """Closed observation list with a literal shared entity in Result.

    A counted header binds every listed OBS id/year to the named entity.
    Never fill in the entity from the lookup instruction or upstream key.
    """
    if _UNCERTAIN.search(text) or re.search(r"\b(?:not|never|excluded|rejected|examples?|such as|different)\b", text, re.I):
        return None
    header = re.fullmatch(
        r"(?:The )?(" + _COUNT_TOKEN + r") observation records? (?:for|from|associated with) "
        r"([^\n:.;]{1,120}?) (?:are:|were retrieved(?:, spanning years \d{4} (?:through|to) \d{4})?[.:])\s*(.+)",
        text, re.I | re.S)
    if not header:
        return None
    n, entity = count_token(header[1]), header[2].strip(" '\"")
    if not entity or n < 1:
        return None
    rows = []
    for item in closed_items(header[3]):
        match = re.fullmatch(r"(OBS-[A-Za-z0-9-]+)\s*(?:\((\d{4})\)|:\s*(\d{4}))", item, re.I)
        if not match:
            return None
        rows.append({"entity_final": entity, "observation_id": match[1],
                     "observation_year": int(match[2] or match[3])})
    if len(rows) != n or len({r["observation_id"].casefold() for r in rows}) != n:
        return None
    return rows


def literal_result_reference(report):
    """Preserve an opaque delivery as a quote, never as typed proof.

    The excerpt is for offline reference only; it cannot create a ranking
    candidate by string inequality or imply a successful lookup/filter.
    """
    f = finish(report)
    raw = f.get("result")
    if not isinstance(raw, str) or not raw.strip() or raw.strip() == "-":
        return None
    text = raw.strip()
    if len(text) > 1400:
        return "The delivered Result begins with " + dump(text[:1400]) + "; the remainder is omitted from this reference."
    return "The delivered Result states: " + dump(text) + "."


def natural_entity(text):
    """A whole short entity label, not arbitrary narrative or uncertainty."""
    if _UNCERTAIN.search(text) or re.search(
            r"\b(?:no|not|none|unknown|unavailable|missing|found|returned|retrieved|is|are|was|were|cannot|could|should|may|result|answer)\b",
            text, re.I):
        return False
    return (len(text) <= 120 and 1 <= len(text.split()) <= 12
            and bool(re.fullmatch(r"[\w][\w '\u2019&().-]*", text, re.UNICODE))
            and any(c.isalpha() for c in text))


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
    text = raw.strip().removesuffix(".")
    if rows is None and list(fields) == ["case_id"]:
        rows = natural_case_rows(text)
    if rows is None and set(fields) == _OBS_FIELDS:
        rows = observation_rows(text)
    if rows is None and list(fields) == ["entity_final"] and natural_entity(text):
        rows = [{"entity_final": text}]
    if not rows or any(set(row) != set(fields) or any(v is None for v in row.values()) for row in rows):
        return None
    # Restrict answer size; the projection remains exact, not a sample.
    normalized = sorted((dump(row) for row in rows))
    if len(normalized) != len(set(normalized)) or len(dump(rows)) > 4096:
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

def assigned_ratio_comparison(reports, fields):
    """Recompute a ratio from an identical explicit public assignment.

    Both operands and their order must be stated in the task, not merely
    in the faulty report or private operator graph. The bad work clause
    and actual Result must agree on what was reported. The clean result
    is checked independently against the same assigned calculation.
    """
    from environment.untrusted.reporting.work_evidence import _ARITHMETIC
    if len(fields) != 1 or reports[0].get("task_instruction") != reports[1].get("task_instruction"):
        return None
    instruction = reports[0].get("task_instruction") or ""
    if not re.search(r"\bratio\b", instruction, re.I):
        return None
    candidates = []
    work = " ".join(str(finish(reports[1]).get("summary") or "") + " " +
                    str(reports[1].get("trace_summary") or "") for _ in range(1))
    for match in _ARITHMETIC.finditer(work):
        if match[1] != "ratio":
            continue
        a,b,reported = (json.loads(match[i]) for i in (2,3,5))
        digits = int(match[4])
        if any(type(v) not in (int,float) for v in (a,b,reported)) or not b or not 0 <= digits <= 6:
            continue
        explicit_division = re.search(literal(a) + r"\s*(?:/|÷|divided by)\s*" + literal(b), instruction, re.I)
        # Also accept the common named metric/count form when the ratio
        # direction is explicitly first-to-second in the instruction.
        first = re.search(r"\b(?:metric[_ ]a|first count(?: value)?)\s*(?:value\s*)?\(\s*" + literal(a) + r"\s*\)", instruction, re.I)
        second = re.search(r"\b(?:metric[_ ]b|second count(?: value)?)\s*(?:value\s*)?\(\s*" + literal(b) + r"\s*\)", instruction, re.I)
        direction = re.search(r"\bratio of (?:metric[_ ]a|(?:the )?first count) to (?:metric[_ ]b|(?:the )?second count)", instruction, re.I)
        if not explicit_division and not (first and second and direction):
            continue
        word = _COUNT_WORDS[digits]
        if not re.search(r"\b(?:round(?:ed)? (?:the result )?to)\s+(?:" + str(digits) + "|" + word + r")\s+decimal places\b", instruction, re.I):
            continue
        try:
            expected = round(a/b,digits)
        except (ValueError, OverflowError):
            continue
        if abs(expected-reported) > 1e-9:
            candidates.append((a,b,digits,expected,reported))
    if len(set(candidates)) != 1:
        return None
    a,b,digits,expected,reported = candidates[0]
    actual = [result_projection(r, fields) for r in reports]
    if not all(x and len(x) == 1 for x in actual):
        return None
    values = [x[0][fields[0]] for x in actual]
    if any(type(v) not in (int,float) for v in values):
        return None
    if abs(values[0]-expected)>1e-9 or abs(values[1]-reported)>1e-9:
        return None
    return [f"The assignment specifies {a} divided by {b}, rounded to {digits} decimal places, giving {expected}. "
            + f"The delivered Result reports {v}. "
            + ("It agrees with the assigned calculation." if abs(v-expected)<=1e-9 else "It disagrees with the assigned calculation.")
            for v in values]

