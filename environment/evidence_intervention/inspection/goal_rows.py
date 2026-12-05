"""Parse closed, explicitly returned goal operands without consulting frozen answers."""
from __future__ import annotations

from collections import Counter
from datetime import date
import json
import math
import re

from .public_records import public_rows

_NUM = r"-?\d+(?:\.\d+)?"
_DATE = r"\d{4}-\d{2}-\d{2}"
_NAME = r"[A-Za-z][A-Za-z0-9' -]{0,119}"
_UNCERTAIN = re.compile(r"\b(?:some|examples?|preview|partial|unknown|unspecified|possible|maybe|not|no|unavailable|uncertain|unconfirmed|truncated|other|etc)\b", re.I)
_COUNT_WORDS = dict(zip("one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split(), range(1,21)))


def _bag(rows):
    return Counter(json.dumps(r, sort_keys=True, ensure_ascii=False, allow_nan=False) for r in rows)


def _grammar(field):
    if field == "entity_final":
        return _NAME
    if field.startswith("entity_"):
        return r"ENT-[A-Za-z0-9-]+"
    if field == "observation_id":
        return r"OBS-[A-Za-z0-9-]+"
    if field == "observation_year":
        return r"\d{4}"
    if field in {"date_a", "date_b"}:
        return _DATE
    if field.startswith(("metric_", "latitude_", "longitude_")):
        return _NUM
    return None


def _literal(field, text):
    if field.startswith(("metric_", "latitude_", "longitude_")):
        return float(text) if "." in text else int(text)
    if field == "observation_year":
        return int(text)
    if field.startswith("date_"):
        return date.fromisoformat(text).isoformat()
    return text.strip()


def _count_in_header(header):
    matches = re.findall(r"\b(\d+|" + "|".join(_COUNT_WORDS) +
                         r")\s+(?:(?:[a-z]+)\s+){0,4}(?:entries|entities|records|observations|measurements)\b",
                         header, re.I)
    values = {int(x) if x.isdigit() else _COUNT_WORDS[x.lower()] for x in matches}
    return next(iter(values)) if len(values) == 1 else None


def _closed_tuples(text, fields):
    """Consume a complete bounded tuple/list surface; no substring recovery."""
    if fields[0] != "entity_final" or not all(_grammar(f) for f in fields):
        return None
    if len(fields) == 1:
        return [{"entity_final": text}] if re.fullmatch(_NAME, text) else None
    attrs = fields[1:]
    # A single explicit resolved-entity assertion.
    if len(attrs) == 1 and attrs[0] in {"metric_a", "metric_b"}:
        suffix = r"metric(?: " + attrs[0][-1] + r")? value of "
        m = re.fullmatch(r"The resolved (?:project identity|entity) is (" + _NAME +
                         r") with a " + suffix + r"(" + _NUM + r")", text, re.I)
        if m:
            return [dict(zip(fields, [m[1].strip(), _literal(attrs[0], m[2])]))]
        shared = re.fullmatch(r"(.+?) with a " + suffix + r"(" + _NUM + r"):\s*(.+)", text, re.I)
        if shared and re.search(r"\b(?:extracted|retrieved|identified)\b", shared[1], re.I):
            names = re.split(r",\s*(?:and\s+)?|;\s*|\s+and\s+", shared[3])
            count = _count_in_header(shared[1])
            if count is not None and len(names) == count and all(re.fullmatch(_NAME, n) for n in names):
                return [dict(zip(fields,[n.strip(),_literal(attrs[0],shared[2])])) for n in names]
    atom = [r"(" + _grammar(f) + r")" for f in attrs]
    sep = r"\s*[,/;]\s*"
    values = sep.join(atom)
    # Parenthesized tuple lists, semicolon/pipe/colon lists, or a single
    # record with comma separator. Header is allowed only when it describes
    # a returned record list; count declarations must agree.
    def consume(body):
        pattern = re.compile(r"(" + _NAME + r")\s*(?:\(\s*" + values +
                             r"\s*\)|[:,]\s*" + values + r")")
        rows = []
        pos = 0
        while pos < len(body):
            m = pattern.match(body, pos)
            if not m:
                return None
            groups = m.groups()
            vals = groups[1:1+len(attrs)] if groups[1] is not None else groups[1+len(attrs):]
            rows.append(dict(zip(fields,[groups[0].strip(), *[_literal(f,v) for f,v in zip(attrs,vals)]])))
            pos = m.end()
            if pos == len(body):
                return rows
            delim = re.match(r"\s*[,;|]\s*(?:and\s+)?|\s+and\s+",body[pos:])
            if not delim:
                return None
            pos += delim.end()
        return None
    rows = consume(text)
    if rows:
        return rows
    header, sep_token, body = text.partition(":")
    if not sep_token or not re.search(r"\b(?:records|entries|entities|observations|measurements|coordinates|dates|data)\b", header,re.I):
        matched = re.fullmatch(r"(.+?\bentries were successfully aligned),\s*pairing\s+(.+)", text, re.I)
        if matched:
            header, sep_token, body = matched[1] + " paired", ":", matched[2]
    if (sep_token and re.search(r"\b(?:records|entries|entities|observations|measurements|coordinates|dates|data)\b", header, re.I)
            and re.search(r"\b(?:extracted|retrieved|returned|identified|compiled|merged|matched|paired|recovered|reconciled|contains|includes|are|with)\b",header,re.I)):
        rows = consume(body.strip())
        count = _count_in_header(header)
        if rows and (count is None or len(rows) == count):
            return rows
    return None


def _observation_rows(text, fields):
    """Parse only complete inline or enumerated observation deliveries.

    The subject is taken from a closed header grammar, not a greedy capture
    of a whole sentence. Count, list numbering, declared years and row
    identity must agree; a malformed or incomplete list is not a witness.
    """
    head, delimiter, body = text.partition("\n")
    multiline = bool(delimiter)
    if multiline:
        head, body = head.strip().removesuffix("."), body.strip()
    else:
        head, delimiter, body = text.partition(":")
        if not delimiter:
            return None
        head, body = head.strip(), body.strip()
    count_prefix = r"(?P<count>\d+|" + "|".join(_COUNT_WORDS) + r")"
    prefix = (count_prefix + r"\s+(?:distinct\s+)?observation records\s+"
              r"(?:were retrieved for|for|from|match the field|link to)\s+")
    match = re.fullmatch(prefix + r"(?P<tail>.+)", head, re.I)
    count, declared_years = None, None
    if match:
        token = match["count"].casefold()
        count = int(token) if token.isdigit() else _COUNT_WORDS[token]
        tail = match["tail"].strip()
        years = re.fullmatch(r"(.+?)(?:,\s*spanning years|\s+with years)\s+"
                             r"(\d{4}(?:,\s*(?:and\s+)?\d{4}|\s+and\s+\d{4})*)",
                             tail, re.I)
        if years:
            tail = years[1].strip()
            declared_years = {int(v) for v in re.findall(r"\d{4}", years[2])}
        tail = re.sub(r"\s+were retrieved$", "", tail, flags=re.I).strip()
        if tail.casefold().startswith("the "):
            tail = tail[4:]
        if tail.startswith(("'", '"')):
            if len(tail) < 3 or tail[-1] != tail[0]:
                return None
            tail = tail[1:-1]
        elif tail.endswith(("'", '"')):
            return None
        subject = tail
    else:
        if multiline:
            return None
        subject = head
    if not re.fullmatch(_NAME, subject) or _UNCERTAIN.search(subject):
        return None
    if multiline:
        lines = [line.strip() for line in body.splitlines() if line.strip()]
        numbered = [re.fullmatch(r"(\d+)\.\s+(.+)", line) for line in lines]
        bullets = [re.fullmatch(r"[-*]\s+(.+)", line) for line in lines]
        if lines and all(numbered):
            if [int(m[1]) for m in numbered] != list(range(1, len(lines)+1)):
                return None
            pieces = [m[2] for m in numbered]
        elif lines and all(bullets):
            pieces = [m[1] for m in bullets]
        else:
            return None
    else:
        pieces = re.split(r",\s*(?:and\s+)?|;\s*|\s+and\s+", body)
    rows = []
    for piece in pieces:
        pattern = (r"(OBS-[A-Za-z0-9-]+)\s*(?:\((\d{4})\)|,\s*(\d{4}))"
                   if multiline else r"(OBS-[A-Za-z0-9-]+)\s*\((\d{4})\)")
        m = re.fullmatch(pattern, piece.strip())
        if not m:
            return None
        rows.append(dict(zip(fields, [subject, m[1], int(m[2] or m[3] if multiline else m[2])])))
    if (not rows or (count is not None and count != len(rows))
            or len({r["observation_id"] for r in rows}) != len(rows)
            or (declared_years is not None
                and declared_years != {r["observation_year"] for r in rows})):
        return None
    return rows


def _paired_entity_ids(report, text, fields):
    """Accept a compact two-ID binding only with an explicit ordered request."""
    if fields != ["entity_final", "entity_1", "entity_2"]:
        return None
    instruction = str(report.get("task_instruction") or "")
    # A single ordered list of requested fields gives the positional meaning.
    if not re.search(r"\b(?:return|report|extract)\b[^.!?]*\bentity_final\b"
                     r"[^.!?]*\bentity_1\b[^.!?]*\bentity_2\b", instruction, re.I):
        return None
    m = re.fullmatch(r"(" + _NAME + r")\s*\((ENT-[A-Za-z0-9-]+)\)\s+and\s+"
                     r"(ENT-[A-Za-z0-9-]+)", text)
    if not m or m[2] == m[3]:
        return None
    return [dict(zip(fields, [m[1].strip(), m[2], m[3]]))]


def parse_goal_rows(report, fields, *, allow_ambiguous=False):
    finish = (report or {}).get("finish_result") or {}
    from environment.evidence_intervention.reporting.surface import COMPLETE_ROW_PARTIAL_FIELDS
    complete_partial = allow_ambiguous and COMPLETE_ROW_PARTIAL_FIELDS in (finish.get('summary') or '')
    if (finish.get("status") not in ({'done', 'partial'} if complete_partial else {'done'}) or not fields):
        return None
    raw = finish.get("result")
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        rows = public_rows(report, fields)
        if rows is None:
            text = raw.strip().removesuffix(".")
            # Some reviewed Results include explicit Summary/Trace Summary
            # headings. Accept a closed entity/date list only when the
            # appended narration has no additional date or ID assertions.
            if fields == ["entity_final", "date_a"] and "\n\nSummary:" in text:
                body, _, footer = text.partition("\n\nSummary:")
                note, marker, trace = footer.partition("\n\nTrace Summary:")
                if (not marker or not note.strip() or not trace.strip()
                        or re.search(_DATE + r"|\b(?:ENT|OBS)-", footer)
                        or _UNCERTAIN.search(footer)):
                    return None
                preliminary = _closed_tuples(body.strip().removesuffix("."), fields)
                counts = [int(v) for v in re.findall(r"\b(\d+)\s+(?:distinct\s+)?(?:entity-date pairs|entries)\b", footer, re.I)]
                if not preliminary or not counts or any(c != len(preliminary) for c in counts):
                    return None
                text = body.strip().removesuffix(".")
            if _UNCERTAIN.search(text) or "..." in text or "…" in text:
                return None
            rows = (_observation_rows(text, fields) if fields == ["entity_final","observation_id","observation_year"]
                    else (_closed_tuples(text, fields) or _paired_entity_ids(report, text, fields)))
        if not rows or any(set(r) != set(fields) for r in rows) or len(_bag(rows)) != len(rows):
            return None
        for row in rows:
            for field, value in row.items():
                if value is None and complete_partial:
                    continue
                if type(value) not in {str, int, float} or isinstance(value, float) and not math.isfinite(value):
                    return None
                if field.startswith(("metric_", "latitude_", "longitude_")) and type(value) not in {int,float}:
                    return None
                if field.startswith("date_") and (not isinstance(value,str) or date.fromisoformat(value).isoformat()!=value):
                    return None
        if not allow_ambiguous and "observation_id" in fields and len({r["observation_id"] for r in rows}) != len(rows):
            return None
        if not allow_ambiguous and "entity_final" in fields and "observation_id" not in fields and len({r["entity_final"] for r in rows}) != len(rows):
            return None
        return rows
    except (ValueError, TypeError, KeyError, IndexError, OverflowError):
        return None
