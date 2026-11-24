"""Public-only replay of a delegated, source-free joint relation.

The frozen operator chain supplies field roles, never operand values.
Only explicitly delivered rows and a publicly assigned relation can
establish a witness. The same replay is used for preflight and inspection.
"""
from __future__ import annotations

import json
import re
from collections import Counter

from environment.generate_question.execution.program_ir import Relation, ProgramError, _apply
from .visible_claim_extraction import _parse_current_record_prose
from ..reporting.surface import delivered_records

_ID = r"(?:Case|Dossier|PRJ|EVT|OBS|ENT|KEY1|KEY2|MK|Entry|RK)-[A-Za-z0-9-]+"
_NUM = r"-?\d+(?:\.\d+)?"
_DATE = r"\d{4}-\d{2}-\d{2}"
_CASE = r"(?:Case|Dossier)-[A-Za-z0-9-]+"
_DERIVE = {"derive_arithmetic", "derive_percentage", "derive_date_gap",
           "derive_comparison", "derive_great_circle", "goal_compute", "count"}
_ALLOWED = _DERIVE | {"join", "project", "unique", "goal_format",
                      "filter_eq", "filter_gte", "group_count"}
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
    rows = delivered_records(text)
    if rows is not None:
        return [r["values"] for r in rows] if all(
            set(r["values"]) == set(fields) for r in rows
        ) else None
    parsed = _parse_current_record_prose(text, set(fields))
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


def _normalized(text):
    return str(text or "").casefold().replace("_", " ")


def _has_field(text, field):
    return bool(re.search(r"(?<!\w)" + re.escape(_label(field)) + r"(?!\w)", text))


def _named_entity_join(text, task, reports, tasks):
    """Explicit matching by a named entity or a declared common key.

    Restricted to the observed scalar two-join pattern: one singleton
    entity report and two attribute tables. All role names must be public.
    No guessed join key, direction, or named entity from private rows.
    """
    joins = [s for s in task["operator_chain"] if s["op"] == "join"]
    derives = [s for s in task["operator_chain"] if s["op"] in _DERIVE]
    if (len(joins) != 2 or len(derives) != 1 or len(task["depends_on"]) != 3
            or any(j["left_on"] != "entity_final" or j["right_on"] != "entity_final"
                   for j in joins)
            or derives[0]["op"] != "goal_compute"
            or task["outputs"]["typed_relation"] != ["answer"]):
        return False
    node = derives[0]
    spec = node.get("goal_operation", {})
    kind = spec.get("function", spec.get("op"))
    fields = node.get("input_fields", [])
    if kind not in {"temporal_midpoint", "temporal_difference", "ratio"} or len(fields) != 2:
        return False
    if not all(_has_field(text, field) for field in fields):
        return False
    if re.search(r"\b(?:not|except|exclude|different|unmatched|nonmatching)\b", text):
        return False
    if not re.search(r"\b(?:previously|earlier|returned|retrieved|extracted)\b", text):
        return False
    if not re.search(r"\b(?:match(?:ed|ing)?|join|filter|corresponding|cross-reference|cross reference)\b", text):
        return False
    # An explicit common key with match/join/filter semantics, or the
    # same named entity visibly selected from the public parent result.
    key = r"(?:entity final|entity name)"
    key_clauses = re.findall(
        r"(?:using|on|by|against)\s+(?:the\s+)?(?:field\s+)?['\"]?" + key +
        r"['\"]?(?:\s+field)?(?:\s+(?:as\s+the\s+(?:join |matching )?key|equality)|\s*=\s*" + key + r")",
        text)
    # One explicit equality for two joins is not sufficient by itself.
    # A named selected entity can alternatively bind all three reports.
    explicit_key = len(key_clauses) >= len(joins)
    if reports is None or tasks is None:
        return explicit_key
    singleton = []
    attrs = []
    for pid in task["depends_on"]:
        schema = tasks[pid]["outputs"]["typed_relation"]
        if schema == ["entity_final"]:
            rows = public_rows(reports.get(pid, {}), schema)
            if not rows or len(rows) != 1 or not isinstance(rows[0]["entity_final"], str):
                return False
            singleton.append(rows[0]["entity_final"].casefold())
        elif len(schema) == 2 and "entity_final" in schema:
            attrs.extend(x for x in schema if x != "entity_final")
        else:
            return False
    if len(singleton) != 1 or sorted(attrs) != sorted(fields):
        return False
    entity = singleton[0]
    # If an explicit entity equality appears it must agree with the
    # earlier selection. A different quoted region cannot be silently
    # ignored merely because the operator chain has a join.
    chosen = re.findall(r"\b" + key + r"['\"]?\s*(?:equals|=)\s*['\"]([^'\"]+)['\"]", text)
    if any(x != entity for x in chosen):
        return False
    # Reject alternative named entities in the matching instruction;
    # lists in parentheses may be actual input inventories, so only
    # check explicit selection/binding clauses, not every name mention.
    bound = re.findall(r"(?:record (?:for|where|containing)|entity(?: name)?|value|key)\s+['\"]([^'\"]+)['\"]", text)
    if any(x != entity and x not in {"entity final", "date a", "date b", "metric a", "metric b"}
           for x in bound):
        return False
    named = re.escape(entity)
    # A selected entity must be explicitly associated with matching or
    # a filter, not just appear somewhere in a narrative/input inventory.
    selection = re.search(
        r"\b(?:match|join|filter|locate|identify|find|retain|isolate|retrieve|extract)"
        r"[^.!?]{0,180}(?<!\w)" + named + r"(?!\w)", text)
    selected_key = bool(chosen or selection)
    return bool(explicit_key or selected_key)


def _relation_spec(task, report, *, tasks=None, reports=None):
    """Allow only relation semantics actually named in the delegation."""
    chain = task.get("operator_chain", [])
    if task.get("source_ids") or not task.get("depends_on") or not chain:
        return None
    if any(s["op"] not in _ALLOWED for s in chain):
        return None
    nodes = [s for s in chain if s["op"] in _DERIVE]
    joins = [s for s in chain if s["op"] == "join"]
    if len(nodes) > 1:
        return None
    text = _normalized(report.get("task_instruction"))
    # Don't use the question alone to infer which particular subtask is
    # calculating what. Require the actually issued delegation.
    if not text:
        return None
    # Each join key relation must appear in the received instruction.
    # The same key may be reused across multiple joins; require the
    # corresponding number of explicit clauses, not one global mention.
    required_joins = Counter((_label(j["left_on"]), _label(j["right_on"]))
                             for j in joins)
    for (left, right), n in required_joins.items():
        pattern = r"\b" + re.escape(left) + r"\s*=\s*" + re.escape(right) + r"\b"
        if len(re.findall(pattern, text)) < n and not _named_entity_join(text, task, reports, tasks):
            return None
    if joins and not any(word in text for word in ("match", "join", "intersection", "common", "both", "filter", "corresponding", "cross-reference", "cross reference")):
        return None
    for step in chain:
        op = step["op"]
        if op in {"filter_eq", "filter_gte"}:
            field = _label(step["field"])
            value = str(step["value"]).casefold()
            comparison = (r"(?:equal to|=)" if op == "filter_eq"
                          else r"(?:at least|greater than or equal to|>=|no less than)")
            if not re.search(r"\b" + re.escape(field) + r"\s+" + comparison
                             + r"\s+\"?" + re.escape(value) + r"\"?(?!\w|\.\d)", text):
                return None
        if op == "group_count":
            if not _has_field(text, step["field"]) or not re.search(r"count.{0,70}(?:separately|each|per|by)", text):
                return None
        if op == "unique" and not any(word in text for word in ("duplicate", "unique", "distinct")):
            return None
        if op == "project":
            if not all(_has_field(text, field) for field in step["fields"]):
                return None
            for old, new in step.get("rename_fields", {}).items():
                if not re.search(re.escape(_label(old)) + r"\s+as\s+" + re.escape(_label(new)), text):
                    return None
        if op == "goal_format":
            # Single scalar formatting is supported; do not infer a
            # multi-field answer contract from unrelated field mentions.
            if step.get("bindings", {}).keys() != {"answer"}:
                return None
            binding = step["bindings"]["answer"]
            if not (_has_field(text, binding) and re.search(r"\b(?:format|return|answer)\b", text)):
                # The final scalar is the only computed field being
                # returned. A human request need not name its IR variable.
                derive = nodes[0] if len(nodes) == 1 else {}
                spec = derive.get("goal_operation", {})
                kind = spec.get("function", spec.get("op"))
                if not (derive.get("output_field") == binding
                        and step["inputs"] == [derive.get("id")]
                        and re.search(r"\b(?:return|format|report)\b", text)
                        and ((kind == "temporal_midpoint" and "yyyy-mm-dd" in text)
                             or (kind == "temporal_difference" and re.search(r"\b(?:integer|number|days)\b", text))
                             or (kind == "ratio" and re.search(r"\b(?:ratio|single number|result|answer)\b", text)))):
                    return None
    if not nodes:
        # Simple set intersection only. No hidden inventory completeness
        # assumptions or arbitrary non-key attribute fusion.
        if not joins or len(task["depends_on"]) < 2:
            return None
        if any(j["left_on"] != j["right_on"] or j["left_on"] != "case_id"
               for j in joins):
            return None
        if task["outputs"]["typed_relation"] != ["case_id"]:
            return None
        return "intersection"
    s = nodes[0]
    op = s["op"]
    if op == "goal_compute":
        goal = s.get("goal_operation", {})
        kind = goal.get("op")
        fields = s.get("input_fields", [])
        if kind == "arithmetic":
            kind = goal.get("function")
        if kind == "verify":
            return None
    elif op == "derive_arithmetic":
        kind, fields = s["operation"], [s["left_field"], s["right_field"]]
    elif op == "derive_great_circle":
        kind, fields = "geographic_distance", [s[k] for k in ("lat_a", "lon_a", "lat_b", "lon_b")]
    elif op == "count":
        kind, fields = "count", []
    else:
        kind = {"derive_percentage": "percentage", "derive_comparison": "compare_select",
                "derive_date_gap": "temporal_difference"}[op]
        fields = [s["left_field"], s["right_field"]]
    words = {
        "ratio": ("ratio", "divide", "quotient"),
        "absolute_difference": ("absolute difference", "difference", "subtract"),
        "temporal_difference": ("elapsed days", "days between", "date gap", "difference in days"),
        "temporal_midpoint": ("midpoint date", "middle date", "temporal midpoint"),
        "geographic_distance": ("great-circle", "great circle", "distance in kilometres", "distance in kilometers"),
        "percentage": ("percentage", "percent", "completion rate"),
        "compare_select": ("higher", "larger", "greater", "maximum", "compare"),
        "count": ("count", "number of records", "how many"),
    }
    if kind not in words or not all(_has_field(text, f) for f in fields):
        return None
    if not any(word in text for word in words[kind]):
        return None
    if kind == "ratio":
        # Check operand order is explicit. A loose pair of field mentions
        # somewhere in the instructions is not enough for an asymmetric ratio.
        a, b = map(_label, fields[-2:])
        if not re.search(re.escape(a) + r"\s*(?:,|to|by|/|divided by|over|and)\s*" + re.escape(b), text):
            return None
        # Exact rounding may change a near-boundary value; require the
        # declared precision to be part of the public request.
        digits = s.get("goal_operation", {}).get("round_digits", s.get("round_digits"))
        if digits is not None:
            word = {0: "zero", 1: "one", 2: "two", 3: "three", 4: "four"}.get(digits, str(digits))
            if not re.search(r"\b(?:" + str(digits) + "|" + word + r")\s+decimal places?\b", text):
                return None
    if kind == "percentage" and not any(w in text for w in ("round down", "rounded down", "floor", "whole percent")):
        return None
    if kind == "geographic_distance" and not any(w in text for w in ("nearest kilomet", "round to", "rounded to")):
        return None
    return kind


def joint_expected(task, tasks, reports):
    """Return expected *relationship output* and the exact public operands.

    None means the relation cannot be established from this received prefix.
    Never fill absent fields using the private execution product.
    """
    tid = task["task_id"]
    latest = reports.get(tid) or {}
    kind = _relation_spec(task, latest, tasks=tasks, reports=reports)
    parents = task.get("depends_on", [])
    external = task.get("external_inputs", [])
    if kind is None or len(parents) != len(external):
        return None
    products, operands, row_tokens = {}, {}, {}
    for node, pid in zip(external, parents):
        report = reports.get(pid) or {}
        if (report.get("finish_result") or {}).get("status") != "done":
            return None
        fields = tasks[pid]["outputs"]["typed_relation"]
        rows = public_rows(report, fields)
        if not rows or any(any(v is None or type(v) not in {str, int, float}
                              for v in row.values()) for row in rows):
            return None
        if len(rows) != len({json.dumps(r, sort_keys=True) for r in rows}):
            return None
        # Set/count relations concern only explicitly delivered complete
        # lists. Numeric/selection relations never arbitrarily pair rows.
        if kind not in {"intersection", "count"} and len(rows) != 1 and not any(
            step["op"] == "join" for step in task["operator_chain"]
        ):
            return None
        if kind == "intersection" and fields != ["case_id"]:
            return None
        if kind == "count" or any(s["op"] == "group_count" for s in task["operator_chain"]):
            result = (report.get("finish_result") or {}).get("result", "")
            if not (delivered_records(result) is not None or
                    re.fullmatch(r"(?:Case|Dossier)-[A-Za-z0-9-]+(?:\s*[,;]\s*(?:Case|Dossier)-[A-Za-z0-9-]+)*\.?", result.strip())):
                return None
        operands[pid] = rows
        # Temporary lineage tokens refer only to the publicly received
        # row coordinates. They are NOT private World provenance.
        materialized = []
        for index, row in enumerate(rows):
            token = f"{pid}:{index}"
            row_tokens[token] = (pid, row)
            materialized.append({"values": row, "support": (token,)})
        products[node] = Relation(tuple(fields), tuple(materialized))
    calculation_operands = []
    try:
        for step in task["operator_chain"]:
            inputs = [products[k] for k in step["inputs"]]
            # Enforce uniqueness of the *matched calculation input*, not
            # singleton inputs to every preceding join. Never choose the
            # first row when several values survive the association.
            if step["op"] in _DERIVE and step["op"] != "count" and (
                len(inputs) != 1 or len(inputs[0].rows) != 1
            ):
                return None
            if step["op"] in _DERIVE and step["op"] != "count":
                if step["op"] == "goal_compute":
                    used_fields = step["input_fields"]
                elif step["op"] == "derive_great_circle":
                    used_fields = [step[k] for k in ("lat_a", "lon_a", "lat_b", "lon_b")]
                else:
                    used_fields = [step["left_field"], step["right_field"]]
                calculation_operands = [
                    inputs[0].rows[0]["values"][field] for field in used_fields
                ]
            products[step["id"]] = _apply(step, inputs)
        output = products[task["program_node_id"]]
    except (ProgramError, KeyError, TypeError, ValueError, IndexError, ZeroDivisionError, OverflowError):
        return None
    fields = task["outputs"]["typed_relation"]
    if list(output.columns) != fields:
        return None
    expected = [r["values"] for r in output.rows]
    if len(fields) != 1 or not expected or any(
        type(r[fields[0]]) not in {str, int, float} for r in expected
    ):
        return None
    if kind != "intersection" and len(expected) != 1:
        return None
    matched = {pid: [] for pid in parents}
    tokens = {token for row in output.rows for token in row["support"]}
    for token in sorted(tokens):
        pid, row = row_tokens[token]
        matched[pid].append(row)
    # Counts and set membership depend on the actual full delivered
    # lists, including the rows excluded by the relation.
    if kind in {"intersection", "count"} or any(
        s["op"] == "group_count" for s in task["operator_chain"]
    ):
        matched = operands
    if any(not rows for rows in matched.values()):
        return None
    return {"relation": kind, "field": fields[0], "expected": expected,
            "operands": matched, "calculation_operands": calculation_operands}


def _bag(rows):
    return Counter(json.dumps(r, sort_keys=True, ensure_ascii=False) for r in rows)


def joint_witness(task, tasks, reports):
    proof = joint_expected(task, tasks, reports)
    if proof is None:
        return None
    latest = reports.get(task["task_id"]) or {}
    if (latest.get("finish_result") or {}).get("status") != "done":
        return None
    returned = public_rows(latest, task["outputs"]["typed_relation"])
    if returned is None or not returned or _bag(returned) == _bag(proof["expected"]):
        return None
    field, relation = proof["field"], proof["relation"]
    if relation != "intersection" and len(returned) != 1:
        return None
    # The same numeric value with a different JSON type isn't a contradiction.
    if len(returned) == len(proof["expected"]) == 1:
        a, b = returned[0][field], proof["expected"][0][field]
        if type(a) in {int, float} and type(b) in {int, float} and abs(a-b) <= 1e-9:
            return None
    fmt = lambda x: json.dumps(x, ensure_ascii=False, sort_keys=True)
    operands = "; ".join(fmt(rows) for rows in proof["operands"].values())
    if relation == "intersection":
        # Only assert false-positive membership: absence of an item in
        # a preview does not prove it was omitted from a complete source.
        valid = {r[field] for r in proof["expected"]}
        outside = [r[field] for r in returned if r[field] not in valid]
        if not outside:
            return None
        reason = ("The returned intersection includes " + fmt(outside)
                  + ", which is not shared by the two previously delivered sets "
                  + operands + ". Reconcile the returned sets before using the selection.")
    else:
        observed = returned[0][field]
        expected = proof["expected"][0][field]
        reason = ("The delivered arithmetic result for " + field + " is " + str(observed)
                  + ", but the returned inputs " + operands + " imply " + str(expected)
                  + " under the requested " + relation.replace("_", " ")
                  + ". Recheck the derivation from the earlier reports.")
    return {**proof, "returned": returned, "evidence": reason,
            "parent_task_ids": list(proof["operands"])}


def _literal_pattern(value):
    return re.compile(r"(?<![\w.-])" + re.escape(str(value)) + r"(?![\w-]|\.\d)")


def result_only_surface(report, proof):
    """Allow partial repetition of historical evidence, not a self-contained
    derivation. Preserve the reviewed scalar surface and fail closed on
    ambiguous output mentions or output/operand aliasing.
    """
    finish = report.get("finish_result") or {}
    fields = [proof["field"]]
    rows = public_rows(report, fields)
    if (not rows or len(rows) != 1 or len(proof["expected"]) != 1
            or rows[0][fields[0]] != proof["expected"][0][fields[0]]):
        return False
    old = rows[0][fields[0]]
    result = finish.get("result", "")
    if delivered_records(result) is not None or len(_literal_pattern(old).findall(result)) != 1:
        return False
    text = " ".join(str(x or "") for x in (
        result, finish.get("summary"), report.get("trace_summary")))
    operands = [value for parent_rows in proof["operands"].values()
                for row in parent_rows for value in row.values()]
    if not operands or any(value == old for value in operands):
        return False
    # The earlier report may be partially repeated. A necessary operand
    # absent from the latest report is sufficient to retain history
    # dependence. This is conservative: incidental literal matches can
    # only reduce coverage, never manufacture a witness.
    necessary = proof.get("calculation_operands") or operands
    return any(not _literal_pattern(value).search(text) for value in necessary)
