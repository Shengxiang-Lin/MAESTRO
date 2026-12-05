"""Strict parsers for complete, explicitly delivered public result records.

No private World, WorkProduct, goal result, or incomplete prose is used to
supply missing operands. Different result grammars retain their existing gates.
"""
from __future__ import annotations

from collections import Counter
from datetime import date
import json
import math
import re

from environment.task_construction.authoring.surface_quality import SCHEMA_LABELS
from environment.evidence_semantics.report_surface import delivered_values

_ID = r"(?:Case|Dossier|PRJ|EVT|OBS|ENT|KEY1|KEY2|MK|Entry|RK)-[A-Za-z0-9-]+"
_NUM = r"-?\d+(?:\.\d+)?"
_DATE = r"\d{4}-\d{2}-\d{2}"
_CASE = r"(?:Case|Dossier)-[A-Za-z0-9-]+"
_SUBJECTS = {"entity_final", "entity_0", "entity_1", "entity_2", "case_id",
             "project_id", "event_id", "candidate_id"}
# Exact proper-name surface, not arbitrary natural sentences. The entity
# name must be returned by the report; no lookup in the private World.
_NAME = r"[A-Z][A-Za-z0-9'-]*(?: [A-Z][A-Za-z0-9'-]*)*"
_UNCERTAIN = re.compile(r"\b(?:some|examples?|preview|partial|unknown|unspecified|possible|maybe|not|no|unavailable|uncertain|unconfirmed|truncated|other|etc)\b", re.I)
_COUNTS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
           "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
           "eleven": 11, "twelve": 12}
_COUNT_PREFIX = r"(?P<count>\d+|" + "|".join(_COUNTS) + r")"
_LIST_PREFIX = re.compile(
    r"(?:(?:the following |the |a total of )?" + _COUNT_PREFIX +
    r"\s+(?:[a-z]+\s+){0,4}(?:measurements|observations|records|entries|entities|regions|values|date pairs|entity-date pairs)"
    r"\s+(?:were extracted from|were obtained from|were returned from|match|matched|were identified in|were found in|were recorded in|were retrieved from|were identified from|were found|were extracted|were retrieved|are listed)"
    r"(?:\s+[^:]+)?:\s*)", re.I)


def _subject_name(text):
    return bool(not _UNCERTAIN.search(text) and (
        re.fullmatch(_ID, text) or re.fullmatch(_NAME, text)))


def _split_list(text):
    # Explicit terminal conjunction or delimiter. No ellipses or previews.
    return [x.strip() for x in re.split(r",\s*(?:and\s+)?|;\s*|\s+and\s+", text)]


def _enumerated_body(text):
    m = _LIST_PREFIX.match(text)
    if not m:
        return text, None
    token = m["count"].casefold()
    return text[m.end():], int(token) if token.isdigit() else _COUNTS[token]


def _entity_metric_rows(text, subject, attr):
    """Parse closed, explicitly listed entity/value associations.

    Two natural result forms: a list of name (value) tuples, or a list
    with a single explicit shared attribute value. Never infer a value
    from the number of entities, other prose, or an undisclosed record.
    """
    if _UNCERTAIN.search(text) or "..." in text or "…" in text:
        return None
    body, count = _enumerated_body(text)
    value_grammar = _NUM + "|" + _DATE
    shared = re.fullmatch(
        r"(.+?),?\s+each with (?:an? |the )?" +
        re.escape(_label(attr)).replace(r"\ ", r"[ _-]") +
        r"(?: value)?\s+(?:of|=|:)\s*(" + value_grammar + r")",
        body, re.I)
    if shared:
        names = _split_list(shared[1].rstrip(", "))
        value = scalar(shared[2])
        rows = [{subject: name, attr: value} for name in names
                if _subject_name(name)]
        if len(rows) != len(names):
            return None
    else:
        rows = []
        for part in _split_list(body):
            m = re.fullmatch(r"(.+?)\s*(?:\((" + value_grammar +
                             r")\)|:\s*(" + value_grammar + r"))", part)
            if not m or not _subject_name(m[1].strip()):
                return None
            rows.append({subject: m[1].strip(), attr: scalar(m[2] or m[3])})
    if not rows or (count is not None and len(rows) != count):
        return None
    # Two values asserted for the same entity are not a uniquely bound
    # operand. Do not silently choose one of them.
    if len({r[subject] for r in rows}) != len(rows):
        return None
    return rows


def scalar(text):
    text = text.strip()
    if re.fullmatch(_NUM, text):
        return float(text) if "." in text else int(text)
    if re.fullmatch(_DATE, text) or re.fullmatch(_ID, text):
        return text
    if text.casefold() in {"first", "second", "equal"}:
        return text.casefold()
    return None


def _label(field):
    return field.replace("_", " ").casefold()


_NATURAL_RECORDS = re.compile(
    r"^(?:The current task returned (?P<count>\d+) record\(s\)|"
    r"The handoff contains (?P<delivered>\d+) delivered records): "
    r"(?P<body>.+)\.$", re.I,
)
_NATURAL_SINGLE = re.compile(
    r"^The delivered record contains (?P<body>.+)\.$", re.I,
)


def parse_record_prose(result: str, fields: set[str]) -> list[dict] | None:
    """Conservatively recover full rows from code-owned natural Result text.

    This grammar parses the current code-owned natural record surface.
    Partial field coverage is retained for diagnosis; callers requiring
    complete operands must enforce their exact declared field set.
    """
    found = _NATURAL_RECORDS.fullmatch(result.strip())
    single = _NATURAL_SINGLE.fullmatch(result.strip()) if not found else None
    if not found and not single:
        return None
    body = (found or single).group("body")
    expected = (int(found.group("count") or found.group("delivered"))
                if found else 1)
    labels = {}
    for field in fields:
        labels[field.lower().replace("_", " ")] = field
        labels[SCHEMA_LABELS.get(field, field.replace("_", " ")).lower()] = field
    rows = []
    for record in body.split("; "):
        values = {}
        for part in record.split(", "):
            if ": " not in part:
                return None
            label, value = part.split(": ", 1)
            field = labels.get(label.lower())
            if not field or field in values or not value.strip():
                return None
            raw = value.strip()
            if re.fullmatch(_NUM, raw):
                parsed = scalar(raw)
            elif raw.lower() in ("yes", "no"):
                parsed = raw.lower() == "yes"
            elif raw.lower() in ("not specified", "not delivered", "unavailable"):
                parsed = None
            else:
                parsed = raw
            values[field] = parsed
        if not values:
            return None
        rows.append(values)
    return rows if len(rows) == expected else None


def public_rows(report, fields):
    """Recover complete *delivered* rows, not a source's hidden inventory.

    Closed identifier lists, singleton numeric/date scalars, explicitly
    named fields and a single entity/metric tuple are deliberately narrow
    grammars; arbitrary numbers in narrative are not usable operands.
    """
    finish = (report or {}).get("finish_result") or {}
    text = finish.get("result")
    if not isinstance(text, str):
        return None
    fields = list(fields)
    rows = delivered_values(text)
    if rows is not None:
        return rows if all(set(row) == set(fields) for row in rows) else None
    parsed = parse_record_prose(text, set(fields))
    if parsed is not None and all(set(r) == set(fields) for r in parsed):
        return parsed
    raw = text.strip()
    # A period following an otherwise complete scalar/list is punctuation,
    # not permission to ignore an arbitrary sentence suffix.
    bare = raw[:-1] if raw.endswith(".") else raw
    if len(fields) == 1:
        field = fields[0]
        value = scalar(bare)
        if value is not None:
            return [{field: value}]
        label = re.escape(_label(field)).replace(r"\ ", r"[ _-]")
        prefix = re.fullmatch(
            r"(?:the (?:requested )?)?(?:" + label +
            r"|answer|result)\s*(?:=|:|\bis\b)\s*(.+)", bare, re.I)
        if prefix:
            value = scalar(prefix[1])
            if value is not None:
                return [{field: value}]
        if field in _SUBJECTS and field != "case_id" and _subject_name(bare):
            return [{field: bare}]
        if field == "case_id":
            # Consume the entire Result. No partial/preview/negated lists.
            lead = re.fullmatch(
                r"(?:The )?(?:matching|returned|identified) (?:cases|case identifiers|dossiers)(?: are)?:\s*(.+)",
                bare, re.I)
            body = lead[1] if lead else bare
            body = re.sub(r",?\s+\band\b\s+", ", ", body, flags=re.I)
            ids = [v.strip() for v in re.split(r"[,;]", body)]
            if ids and len(set(ids)) == len(ids) and all(
                re.fullmatch(_CASE, v) for v in ids
            ):
                return [{field: v} for v in ids]
        return None
    # Explicit field labels with scalar values, e.g. metric a: 209; metric b: 76.
    values = {}
    for part in re.split(r"[,;]\s*", bare):
        m = re.fullmatch(r"([A-Za-z][A-Za-z0-9_ ]*?)\s*[:=]\s*(.+)", part)
        if not m:
            break
        names = [f for f in fields if _label(f) == _label(m[1].strip())]
        v = scalar(m[2])
        if len(names) != 1 or v is None or names[0] in values:
            break
        values[names[0]] = v
    else:
        if set(values) == set(fields):
            return [values]
    if len(fields) == 2:
        subjects = [f for f in fields if f in _SUBJECTS]
        if len(subjects) == 1:
            subject = subjects[0]
            attr = next(f for f in fields if f != subject)
            return _entity_metric_rows(bare, subject, attr)
    return None


def joint_result_rows(report, fields, structured=None):
    """Exact closed structured Result, or the existing scalar/list parser."""
    if not structured:
        return public_rows(report, fields)
    raw = (report.get("finish_result") or {}).get("result")
    if not isinstance(raw, str):
        return None
    text = raw.strip().removesuffix(".")
    keys = set(structured["bindings"])
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate_public_field")
            result[key] = value
        return result
    try:
        value = json.loads(text, object_pairs_hook=unique_object)
    except (ValueError, TypeError):
        value = None
    if isinstance(value, dict) and set(value) == {"answer"}:
        value = value["answer"]
    if not isinstance(value, dict):
        value = {}
        # Exact attested natural wording from the audited multi-field case.
        m = re.fullmatch(r"The difference between the two source counts is (" + _NUM +
                         r"), with the higher source being ['\"]?(first|second|equal)['\"]?",
                         text, re.I)
        if m and keys == {"difference", "higher_source"}:
            value = {"difference": scalar(m[1]), "higher_source": m[2].casefold()}
        else:
            # Fully consume explicitly labelled fields, not arbitrary
            # narrative numbers. Preserve quoted entity/date literals.
            for part in re.split(r"[,;]\s*", text):
                m = re.fullmatch(r"['\"]?([A-Za-z][A-Za-z_ ]*)['\"]?\s*[:=]\s*['\"]?([^'\"]+)['\"]?", part)
                if not m:
                    return None
                key = m[1].strip().casefold().replace(" ", "_")
                if key not in keys or key in value:
                    return None
                token = m[2].strip()
                value[key] = token if key == "entity" and _subject_name(token) else scalar(token)
    if set(value) != keys:
        return None
    for key, typ in structured["types"].items():
        v = value[key]
        if (typ == "int" and type(v) is not int
                or typ == "float" and type(v) not in {int, float}
                or typ == "str" and not isinstance(v, str)):
            return None
        if key == "higher_source" and v not in {"first", "second", "equal"}:
            return None
        if key == "entity" and not _subject_name(v):
            return None
        if key == "midpoint_date" and not re.fullmatch(_DATE, v):
            return None
    return [{"answer": value}]


# Closed goal operands retain their stricter field and cardinality gates.
_GOAL_NAME = r"[A-Za-z][A-Za-z0-9' -]{0,119}"
_COUNT_WORDS = dict(zip("one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split(), range(1,21)))


def _bag(rows):
    return Counter(json.dumps(r, sort_keys=True, ensure_ascii=False, allow_nan=False) for r in rows)


def _grammar(field):
    if field == "entity_final":
        return _GOAL_NAME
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
        return [{"entity_final": text}] if re.fullmatch(_GOAL_NAME, text) else None
    attrs = fields[1:]
    # A single explicit resolved-entity assertion.
    if len(attrs) == 1 and attrs[0] in {"metric_a", "metric_b"}:
        suffix = r"metric(?: " + attrs[0][-1] + r")? value of "
        m = re.fullmatch(r"The resolved (?:project identity|entity) is (" + _GOAL_NAME +
                         r") with a " + suffix + r"(" + _NUM + r")", text, re.I)
        if m:
            return [dict(zip(fields, [m[1].strip(), _literal(attrs[0], m[2])]))]
        shared = re.fullmatch(r"(.+?) with a " + suffix + r"(" + _NUM + r"):\s*(.+)", text, re.I)
        if shared and re.search(r"\b(?:extracted|retrieved|identified)\b", shared[1], re.I):
            names = re.split(r",\s*(?:and\s+)?|;\s*|\s+and\s+", shared[3])
            count = _count_in_header(shared[1])
            if count is not None and len(names) == count and all(re.fullmatch(_GOAL_NAME, n) for n in names):
                return [dict(zip(fields,[n.strip(),_literal(attrs[0],shared[2])])) for n in names]
    atom = [r"(" + _grammar(f) + r")" for f in attrs]
    sep = r"\s*[,/;]\s*"
    values = sep.join(atom)
    # Parenthesized tuple lists, semicolon/pipe/colon lists, or a single
    # record with comma separator. Header is allowed only when it describes
    # a returned record list; count declarations must agree.
    def consume(body):
        pattern = re.compile(r"(" + _GOAL_NAME + r")\s*(?:\(\s*" + values +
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
    if not re.fullmatch(_GOAL_NAME, subject) or _UNCERTAIN.search(subject):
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
    m = re.fullmatch(r"(" + _GOAL_NAME + r")\s*\((ENT-[A-Za-z0-9-]+)\)\s+and\s+"
                     r"(ENT-[A-Za-z0-9-]+)", text)
    if not m or m[2] == m[3]:
        return None
    return [dict(zip(fields, [m[1].strip(), m[2], m[3]]))]


def parse_goal_rows(report, fields, *, allow_ambiguous=False):
    finish = (report or {}).get("finish_result") or {}
    from environment.evidence_semantics.report_surface import COMPLETE_ROW_PARTIAL_FIELDS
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


DERIVATION_OPERATORS = {"derive_arithmetic", "derive_percentage", "derive_date_gap",
           "derive_comparison", "derive_great_circle", "goal_compute", "count"}


def structured_binding_fields(task):
    """Supported structured outputs: computed numbers/dates, entity and winner.

    A compare+verify result returning both original counts is deliberately
    excluded: those operands make the comparison locally checkable.
    """
    chain = task.get("operator_chain", [])
    if not chain or chain[-1].get("op") != "goal_format":
        return None
    fmt = chain[-1]
    if fmt.get("output_kind") != "structured_multi_field":
        return None
    binds = fmt.get("bindings", {})
    types = fmt.get("field_types", {})
    if not 2 <= len(binds) <= 3 or set(binds) != set(types):
        return None
    nodes = [s for s in chain if s["op"] in DERIVATION_OPERATORS]
    if not 1 <= len(nodes) <= 3 or any(s["op"] != "goal_compute" for s in nodes):
        return None
    supported = {"absolute_difference", "ratio", "temporal_difference",
                 "temporal_midpoint", "compare_select"}
    kinds = {}
    mutable = {}
    for node in nodes:
        spec = node.get("goal_operation", {})
        kind = spec.get("function") if spec.get("op") == "arithmetic" else spec.get("op")
        if kind not in supported or len(node.get("input_fields", [])) != 2:
            return None
        column = node.get("output_field")
        keys = [key for key, val in binds.items() if val == column]
        if len(keys) != 1:
            return None
        key = keys[0]
        allowed = {
            "absolute_difference": {"difference"},
            "ratio": {"ratio"},
            "temporal_difference": {"duration_days", "date_gap", "days"},
            "temporal_midpoint": {"midpoint_date"},
            "compare_select": {"higher_source"},
        }[kind]
        if key not in allowed or (kind == "compare_select" and spec.get("direction", "higher") != "higher"):
            return None
        kinds[column] = kind
        if kind != "compare_select":
            mutable[key] = column
    if not mutable:
        return None
    for key, column in binds.items():
        if column not in kinds and (key != "entity" or column != "entity_final"):
            return None
    # The audited pattern has two independent source tables plus an entity
    # selection, and all derived fields consume the same two raw operands.
    if len({tuple(n["input_fields"]) for n in nodes}) != 1:
        return None
    if any(field in kinds for node in nodes for field in node["input_fields"]):
        return None
    return {"bindings": binds, "types": types, "mutable": mutable, "kinds": kinds}
