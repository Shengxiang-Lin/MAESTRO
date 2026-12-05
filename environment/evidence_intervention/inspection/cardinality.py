"""Public-only filtered cardinality of a closed, entity-scoped observation ledger.

The IR identifies the intended field roles, not facts. All counted IDs,
years, scope and threshold must be present in the delivered evidence.
"""
from __future__ import annotations

import json
import re

from .joint_evidence import _literal_pattern, _report_text
from environment.evidence_semantics.public_records import _subject_name

_ID = r"OBS-[A-Fa-f0-9]+"
_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
_OPEN = re.compile(r"\b(?:partial|preview|some of|not all|for example|examples?|including others|truncated|incomplete|sample of)\b|\.{3}|…", re.I)


def cardinality_contract(task):
    """Recognize the existing filter -> group count -> project binding."""
    chain = task.get("operator_chain") or []
    if (task.get("source_ids") or not task.get("depends_on") or len(chain) < 4
            or task.get("outputs", {}).get("typed_relation") != ["answer"]):
        return None
    filt, count, project = chain[:3]
    fmt = chain[-1]
    if (filt.get("op") != "filter_gte" or filt.get("field") != "observation_year"
            or type(filt.get("value")) is not int
            or len(filt.get("inputs", [])) != 1
            or count.get("op") != "group_count" or count.get("field") != "entity_final"
            or count.get("inputs") != [filt["id"]]
            or project.get("op") != "project" or project.get("inputs") != [count["id"]]
            or set(project.get("fields", [])) != {"entity_final", "count"}
            or project.get("rename_fields") != {"count": "observation_count"}
            or fmt.get("op") != "goal_format"):
        return None
    bindings = fmt.get("bindings", {})
    key = "answer" if bindings == {"answer": "observation_count"} else "observation_count"
    if (bindings.get(key) != "observation_count"
            or fmt.get("field_types", {}).get(key) != "int"
            or (key == "observation_count" and fmt.get("output_kind") != "structured_multi_field")):
        return None
    # Metric joins can be built before the count joins the target. Track
    # the count-bearing path instead of requiring every node to consume it.
    available = set(task.get("external_inputs", [])) | {project["id"]}
    carries_count = {project["id"]}
    for node in chain[3:]:
        inputs = node.get("inputs", [])
        if not inputs or not set(inputs) <= available:
            return None
        if node["op"] == "join":
            if (len(inputs) != 2 or node.get("left_on") != "entity_final"
                    or node.get("right_on") != "entity_final"
                    or sum(i in carries_count for i in inputs) > 1):
                return None
        elif node["op"] in {"goal_compute", "goal_format"}:
            if len(inputs) != 1 or node.get("output_field") == "observation_count":
                return None
        else:
            return None
        if any(i in carries_count for i in inputs):
            carries_count.add(node["id"])
        available.add(node["id"])
    if fmt["id"] not in carries_count:
        return None
    external = task.get("external_inputs", [])
    if len(external) != len(task["depends_on"]) or filt["inputs"][0] not in external:
        return None
    return {"ledger_task": task["depends_on"][external.index(filt["inputs"][0])],
            "threshold": filt["value"], "key": key, "bindings": bindings,
            "count_node": count["id"]}


def closed_ledger(report):
    """Fully consume audited tuple/list surfaces; reject open or duplicate rows."""
    finish = (report or {}).get("finish_result") or {}
    if finish.get("status") != "done" or not isinstance(finish.get("result"), str):
        return None
    text = finish["result"].strip().removesuffix(".")
    if _OPEN.search(_report_text(report)):
        return None
    rows = []
    for part in re.split(r";\s*", text):
        m = re.fullmatch(r"(?:(?P<entity>[^,;]+),\s*)?(?P<id>" + _ID +
                         r"),\s*(?P<year>\d{4})", part)
        if not m:
            break
        entity = m["entity"] or (rows[0]["entity_final"] if rows else "")
        rows.append({"entity_final": entity.strip(), "observation_id": m["id"],
                     "observation_year": int(m["year"])})
    else:
        return _valid_ledger(rows)
    if ":" in text:
        header, body = text.split(":", 1)
    else:
        m = re.fullmatch(r"(.+?)(?:, with observation IDs |, including | including )(" + _ID + r".*)", text, re.I)
        if not m:
            return None
        header, body = m.groups()
    header = header.strip()
    m = re.fullmatch(
        r"(?:The )?(?P<n>\d+|[A-Za-z]+) (?:observation records|observations) "
        r"(?:match |for |link to |are linked to |are recorded for )(?P<entity>.+?)(?: were retrieved| are)?",
        header, re.I)
    expected = None
    if m:
        token = m["n"].casefold()
        expected = int(token) if token.isdigit() else _WORDS.get(token)
        if expected is None:
            return None
        entity = re.sub(r"^(?:the entity |the dossier for |the )", "", m["entity"], flags=re.I)
        entity = re.sub(r"(?:, with years ranging from| with observation years spanning) \d{4} to \d{4}$", "", entity)
    else:
        entity = header
        # An uncounted 'including' list does not certify completeness.
        if ":" not in text:
            return None
    entity = entity.strip(" '\"")
    rows = []
    for part in re.split(r",\s*(?:and\s+)?|\s+and\s+", body.strip()):
        m = re.fullmatch(r"(" + _ID + r")\s*\((\d{4})\)", part.strip())
        if not m:
            return None
        rows.append({"entity_final": entity, "observation_id": m[1], "observation_year": int(m[2])})
    if expected is not None and len(rows) != expected:
        return None
    return _valid_ledger(rows)


def _valid_ledger(rows):
    if (not rows or len({r["entity_final"] for r in rows}) != 1
            or not _subject_name(rows[0]["entity_final"])
            or len({r["observation_id"].casefold() for r in rows}) != len(rows)):
        return None
    return rows


def _count_matches(text):
    # A labelled count or a quantity explicitly modifying observations.
    # Do not extract an arbitrary integer from a mixed-field narrative.
    return list(re.finditer(
        r"\bobservation[ _]count[\"']?\s*(?:is|of|:|=)\s*(\d+)\b"
        r"|\b(\d+)\s+(?:(?:distinct|logged|qualifying|eligible|retained|filtered)\s+)*observation(?: records)?s?\b",
        text, re.I))


def count_result(report, contract):
    finish = (report or {}).get("finish_result") or {}
    if finish.get("status") != "done" or not isinstance(finish.get("result"), str):
        return None
    text = finish["result"].strip().removesuffix(".")
    if _OPEN.search(text) or re.search(r"\b(?:before|less than|at most|excluding|except)\b", text, re.I):
        return None
    if contract["key"] == "answer" and re.fullmatch(r"\d+", text):
        return int(text)
    def unique(pairs):
        obj = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError("duplicate_field")
            obj[k] = v
        return obj
    try:
        obj = json.loads(text, object_pairs_hook=unique)
    except (TypeError, ValueError):
        if text.startswith(("{", "[")):
            return None
        obj = None
    if isinstance(obj, dict):
        if set(obj) == {"answer"} and contract["key"] != "answer":
            obj = obj["answer"]
        if isinstance(obj, dict) and set(obj) == set(contract["bindings"]):
            v = obj.get(contract["key"])
            return v if type(v) is int and v >= 0 else None
        return None
    matches = _count_matches(text)
    return int(matches[0][1] or matches[0][2]) if len(matches) == 1 else None


def ledger_copied(text, rows):
    return bool(rows) and all(re.search(
        re.escape(row["observation_id"]) + r"[^A-Za-z0-9]{1,12}" +
        str(row["observation_year"]) + r"(?!\d)", text)
        for row in rows)


def cardinality_expected(task, tasks, reports, contract):
    ledger_id = contract["ledger_task"]
    parent = tasks.get(ledger_id) or {}
    if set(parent.get("outputs", {}).get("typed_relation", [])) != {
        "entity_final", "observation_id", "observation_year"
    }:
        return None
    latest = reports.get(task["task_id"]) or {}
    ledger_report = reports.get(ledger_id) or {}
    rows = closed_ledger(ledger_report)
    if rows is None:
        return None
    entity = rows[0]["entity_final"]
    text = str(latest.get("task_instruction") or "")
    threshold = str(contract["threshold"])
    if (not re.search(r"\b(?:count|number of)\b", text, re.I)
            or not re.search(r"\b(?:observation records|observations|observation[ _]year)\b", text, re.I)
            or not re.search(r"(?<!\w)" + re.escape(entity) + r"(?!\w)", text, re.I)
            or not re.search(r"(?:at least|in or after|on or after|greater than or equal to|>=)\s*" +
                             threshold + r"\b|\bfrom\s+" + threshold + r"\s+onward\b|\b" + threshold + r"\+", text, re.I)):
        return None
    # Ambiguous alternative thresholds or explicit exclusions fail closed.
    if re.search(r"\b(?:before|less than|at most|exclude|excluding|except|not count)\b", text, re.I):
        return None
    thresholds = re.findall(r"(?:at least|in or after|on or after|greater than or equal to|>=)\s*(\d{4})", text, re.I)
    if any(x != threshold for x in thresholds):
        return None
    # The ledger must not itself directly assert the filtered count.
    if re.search(r"\b\d+\s+(?:qualifying|eligible|filtered|retained)\s+observations?\b|\b(?:qualifying|eligible|filtered|2025\+)\s+count\s*(?:is|=|:)\s*\d+", _report_text(ledger_report), re.I):
        return None
    expected = sum(r["observation_year"] >= contract["threshold"] for r in rows)
    if not expected:  # group_count has no group for an empty input
        return None
    field = "observation_count"
    return {"relation": "filtered_cardinality", "field": field,
            "expected": [{field: expected}], "operands": {ledger_id: rows},
            "calculation_operands": [v for r in rows for v in (r["observation_id"], r["observation_year"])],
            "cardinality": contract, "entity": entity}


def count_surface(report, proof):
    old = proof["expected"][0][proof["field"]]
    return (("entity" not in proof["cardinality"]["bindings"] or _literal_pattern(proof["entity"]).search(report["finish_result"]["result"]))
            and count_result(report, proof["cardinality"]) == old
            and len(_literal_pattern(old).findall(report["finish_result"]["result"])) == 1
            and not ledger_copied(_report_text(report), next(iter(proof["operands"].values()))))


def cardinality_witness(report, proof):
    actual = count_result(report, proof["cardinality"])
    expected = proof["expected"][0][proof["field"]]
    rows = next(iter(proof["operands"].values()))
    if actual is None or actual == expected or ledger_copied(_report_text(report), rows):
        return None
    # If an explicit structured entity is returned, require the same scope.
    if "entity" in proof["cardinality"]["bindings"] and not _literal_pattern(proof["entity"]).search(report["finish_result"]["result"]):
        return None
    return {**proof, "returned": [{proof["field"]: actual}],
            "evidence": ("The returned observation count is " + str(actual)
                         + ", but counting distinct observation IDs for " + proof["entity"]
                         + " dated at least " + str(proof["cardinality"]["threshold"])
                         + " in the delivered observation ledger yields " + str(expected)
                         + ". Recheck this count from the earlier returned records."),
            "parent_task_ids": list(proof["operands"])}
