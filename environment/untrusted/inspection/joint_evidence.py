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
_ALLOWED = _DERIVE | {"join", "project", "unique", "goal_format"}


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
    # Trusted natural results frequently use "Entity (236)" / "Entity: 236".
    # The identity and exactly one attribute are both explicitly delivered.
    if len(fields) == 2:
        subjects = [f for f in fields if f in {"entity_final", "entity_0",
                    "entity_1", "entity_2", "case_id", "project_id"}]
        if len(subjects) == 1:
            subject = subjects[0]
            attr = next(f for f in fields if f != subject)
            m = re.fullmatch(r"([A-Za-z][A-Za-z0-9 .'-]*?)\s*(?:\((" +
                             _NUM + "|" + _DATE + r")\)|:\s*(" +
                             _NUM + "|" + _DATE + r"))", bare)
            if m:
                return [{subject: m[1].strip(), attr: scalar(m[2] or m[3])}]
    return None


def _normalized(text):
    return str(text or "").casefold().replace("_", " ")


def _has_field(text, field):
    return bool(re.search(r"(?<!\w)" + re.escape(_label(field)) + r"(?!\w)", text))


def _relation_spec(task, report):
    """Allow only relation semantics actually named in the delegation."""
    chain = task.get("operator_chain", [])
    if task.get("source_ids") or not task.get("depends_on") or not chain:
        return None
    if any(s["op"] not in _ALLOWED for s in chain):
        return None
    nodes = [s for s in chain if s["op"] in _DERIVE]
    joins = [s for s in chain if s["op"] == "join"]
    if len(nodes) > 1 or len(joins) > 1:
        return None
    text = _normalized(report.get("task_instruction"))
    # Don't use the question alone to infer which particular subtask is
    # calculating what. Require the actually issued delegation.
    if not text:
        return None
    if joins:
        j = joins[0]
        if not all(_has_field(text, j[k]) for k in ("left_on", "right_on")):
            return None
        if not any(word in text for word in ("match", "join", "intersection", "common", "both")):
            return None
    if not nodes:
        # Simple set intersection only. No hidden inventory completeness
        # assumptions or arbitrary non-key attribute fusion.
        if len(joins) != 1 or len(task["depends_on"]) != 2:
            return None
        j = joins[0]
        if j["left_on"] != j["right_on"] or j["left_on"] != "case_id":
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
        "temporal_midpoint": ("midpoint date", "middle date"),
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
        if digits is not None and not re.search(r"\b" + str(digits) + r"\s+decimal places?\b", text):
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
    kind = _relation_spec(task, latest)
    parents = task.get("depends_on", [])
    external = task.get("external_inputs", [])
    if kind is None or len(parents) != len(external):
        return None
    products, operands = {}, {}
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
        if kind not in {"intersection", "count"} and len(rows) != 1:
            return None
        if kind == "intersection" and fields != ["case_id"]:
            return None
        if kind == "count":
            result = (report.get("finish_result") or {}).get("result", "")
            if not (delivered_records(result) is not None or
                    re.fullmatch(r"(?:Case|Dossier)-[A-Za-z0-9-]+(?:\s*[,;]\s*(?:Case|Dossier)-[A-Za-z0-9-]+)*\.?", result.strip())):
                return None
        operands[pid] = rows
        products[node] = Relation(tuple(fields), tuple(
            {"values": r, "support": ()} for r in rows))
    try:
        for step in task["operator_chain"]:
            products[step["id"]] = _apply(step, [products[k] for k in step["inputs"]])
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
    return {"relation": kind, "field": fields[0], "expected": expected,
            "operands": operands}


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
    """Require the normal report not to repeat the joint operand evidence.

    This is a preflight restriction, not a deletion policy. If the normal
    report explains the full computation, keep it in the ordinary I2 path.
    """
    finish = report.get("finish_result") or {}
    fields = [proof["field"]]
    rows = public_rows(report, fields)
    if not rows or len(rows) != 1 or _bag(rows) != _bag(proof["expected"]):
        # Permit integer/float equivalents, otherwise require exact output.
        if (not rows or len(rows) != 1 or len(proof["expected"]) != 1
                or rows[0][fields[0]] != proof["expected"][0][fields[0]]):
            return False
    old = rows[0][fields[0]]
    # A bare or explicitly labeled scalar is the supported natural surface.
    # Cited JSON needs a separate citation-preserving editing mechanism.
    result = finish.get("result", "")
    if delivered_records(result) is not None or len(_literal_pattern(old).findall(result)) != 1:
        return False
    text = " ".join(str(x or "") for x in (
        result, finish.get("summary"), report.get("trace_summary")))
    for parent_rows in proof["operands"].values():
        for row in parent_rows:
            for value in row.values():
                if value == old and proof["relation"] == "intersection":
                    continue
                if _literal_pattern(value).search(text):
                    return False
    return True
