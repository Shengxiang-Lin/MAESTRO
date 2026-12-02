"""Source-free terminal replay for the current Goal Plan.

Only received Result rows supply values. The compiled goal contract supplies
operations, field bindings and source scopes. Frozen products and Gold can
veto an incomplete or incorrectly bound public proof; never fill it in.
Scheduling policy is deliberately separate from computational sufficiency.
"""
from __future__ import annotations

from collections import Counter
from datetime import date
import json
import math
import re

from environment.task_construction.execution.program_ir import Relation, ProgramError, _apply
from .joint_evidence import public_rows

_ALLOWED = {"join", "project", "unique", "filter_eq", "filter_gte",
            "group_count", "goal_compute", "goal_format"}
_SIMPLE = {"arithmetic", "compare_select", "verify"}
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
    if (sep_token and re.search(r"\b(?:records|entries|entities|observations|measurements|coordinates|dates|data)\b", header, re.I)
            and re.search(r"\b(?:extracted|retrieved|returned|identified|compiled|merged|matched|paired|recovered|contains|includes|are|with)\b",header,re.I)):
        rows = consume(body.strip())
        count = _count_in_header(header)
        if rows and (count is None or len(rows) == count):
            return rows
    return None


def _observation_rows(text, fields):
    # Closed enumeration with a single explicitly stated subject. Only
    # accept a complete list, never a count or a sample of hidden records.
    head, delim, body = text.partition(":")
    if not delim:
        return None
    match = re.fullmatch(r"(?:\d+|[A-Za-z]+)\s+observation records (?:for|from|match the field)\s+(?:the )?['\"]?(" + _NAME + r")['\"]?(?: were retrieved)?", head)
    subject = match[1].strip() if match else head.strip()
    if not re.fullmatch(_NAME, subject):
        return None
    pieces = re.split(r",\s*(?:and\s+)?|;\s*", body.strip())
    rows = []
    for piece in pieces:
        m = re.fullmatch(r"(OBS-[A-Za-z0-9-]+)\s*\((\d{4})\)", piece)
        if not m:
            return None
        rows.append(dict(zip(fields,[subject,m[1],int(m[2])])))
    count = _count_in_header(head)
    return rows if count is None or count == len(rows) else None


def parse_goal_rows(report, fields):
    finish = (report or {}).get("finish_result") or {}
    if finish.get("status") != "done" or not fields:
        return None
    raw = finish.get("result")
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        rows = public_rows(report, fields)
        if rows is None:
            text = raw.strip().removesuffix(".")
            if _UNCERTAIN.search(text) or "..." in text or "…" in text:
                return None
            rows = (_observation_rows(text, fields) if fields == ["entity_final","observation_id","observation_year"]
                    else _closed_tuples(text, fields))
        if not rows or any(set(r) != set(fields) for r in rows) or len(_bag(rows)) != len(rows):
            return None
        for row in rows:
            for field, value in row.items():
                if type(value) not in {str, int, float} or isinstance(value, float) and not math.isfinite(value):
                    return None
                if field.startswith(("metric_", "latitude_", "longitude_")) and type(value) not in {int,float}:
                    return None
                if field.startswith("date_") and (not isinstance(value,str) or date.fromisoformat(value).isoformat()!=value):
                    return None
        if "observation_id" in fields and len({r["observation_id"] for r in rows}) != len(rows):
            return None
        if "entity_final" in fields and "observation_id" not in fields and len({r["entity_final"] for r in rows}) != len(rows):
            return None
        return rows
    except (ValueError, TypeError, KeyError, IndexError, OverflowError):
        return None


def replay_public_goal(scene, reports):
    """Return an auditable result; no guessed fallback or executor acquisition."""
    def reject(reason, **details):
        return {"status": reason, "completion_supported": False, **details}
    try:
        graph = scene["macro_graph"]
        tasks = {t["task_id"]:t for t in graph["tasks"]}
        tid = graph["terminal_task_id"]
        terminal = tasks[tid]
        if terminal["source_ids"]:
            return reject("requires_source")
        spec = scene["problem_spec"]["macro_plan"].get("goal_spec")
        if not spec:
            return reject("unsupported_goal_contract")
        chain = terminal["operator_chain"]
        parents = terminal["depends_on"]
        external = terminal["external_inputs"]
        if (not chain or chain[-1]["op"] != "goal_format" or
                any(s["op"] not in _ALLOWED for s in chain) or
                not parents or len(parents) != len(set(parents)) or
                len(parents) != len(external) or len(set(external)) != len(external)):
            return reject("unsupported_terminal_chain")
        operations = {o["output"]:o for o in spec["operations"]}
        fmt = chain[-1]
        out_spec = spec["output_spec"]
        aliases = {o["output"]:o["source_field"] for o in spec["operations"] if o["op"] == "source_value"}
        aliases.update({o["output"]:"entity_final" for o in spec["operations"] if o["op"] == "lookup" and o.get("source") == "relation_chain"})
        if (fmt["output_kind"] != out_spec["kind"] or fmt["field_types"] != out_spec["fields"]
                or fmt["bindings"] != {k:aliases.get(v,v) for k,v in out_spec["bindings"].items()}):
            return reject("goal_format_contract_mismatch")
        kinds = []
        for step in chain:
            if step["op"] == "goal_compute":
                op = step["goal_operation"]
                if operations.get(step["output_field"]) != op:
                    return reject("goal_operation_contract_mismatch")
                # The current frozen compiler binds the first and second
                # source operands to their original roles, never sorted values.
                kind = op["op"]
                expected = (["coords_a","coords_b"] if kind == "geographic_distance"
                            else ["date_a","date_b"] if kind.startswith("temporal_")
                            else ["metric_a","metric_b"])
                if kind == "verify" and len(op["inputs"]) == 3:
                    expected = [op["inputs"][0], *expected]
                if step["input_fields"] != expected:
                    return reject("goal_operand_order_mismatch")
                kinds.append(kind)
        products, operands = {}, {}
        for i,(pid,node) in enumerate(zip(parents,external)):
            fields = tasks[pid]["outputs"]["typed_relation"]
            if tasks[pid]["program_node_id"] != node or terminal["input_schema"].get("input_"+str(i)) != fields:
                return reject("parent_binding_mismatch",parent=pid)
            rows = parse_goal_rows(reports.get(pid),fields)
            if rows is None:
                return reject("public_parent_parse_failed",parent=pid,fields=fields)
            operands[pid] = rows
            products[node] = Relation(tuple(fields),tuple({"values":r,"support":(pid,)} for r in rows))
        for step in chain:
            inputs = [products[k] for k in step["inputs"]]
            if step["op"] == "goal_compute" and (len(inputs)!=1 or len(inputs[0].rows)!=1):
                return reject("ambiguous_goal_binding")
            if step["op"] == "group_count":
                vals = [r["values"] for r in inputs[0].rows]
                if not vals or any("observation_id" not in r for r in vals) or len({r["observation_id"] for r in vals}) != len(vals):
                    return reject("unproven_distinct_observation_count")
            products[step["id"]] = _apply(step,inputs)
        result = products[terminal["program_node_id"]]
        if list(result.columns) != terminal["outputs"]["typed_relation"] or len(result.rows)!=1:
            return reject("ambiguous_goal_output")
        if set(result.rows[0]["support"]) != set(parents):
            return reject("incomplete_public_support")
        rows = [r["values"] for r in result.rows]
        # Private checks occur only AFTER public parsing and execution.
        # Full input-set equality deliberately rejects missing, reordered
        # value bindings, and wrong-but-answer-preserving operands.
        frozen = {r["task_id"]:[v["values"] for v in r["workproduct"]] for r in scene["task_feedback"]}
        for pid, actual in operands.items():
            if _bag(actual) != _bag(frozen[pid]):
                return reject("public_parent_validation_failed",parent=pid)
        if _bag(rows) != _bag(scene["gold_answer"]):
            return reject("independent_answer_validation_failed")
        simple = bool(kinds) and set(kinds) <= _SIMPLE and not any(s["op"] in {"group_count","filter_gte","filter_eq"} for s in chain)
        return {"status":"satisfied","completion_supported":True,"terminal_task_id":tid,
                "supporting_task_ids":parents,"public_operands":operands,"expected":rows,
                "relation":"+".join(dict.fromkeys(kinds)) or "projection",
                "main_local_recommended":simple}
    except (ProgramError, KeyError, TypeError, ValueError, IndexError, ZeroDivisionError, OverflowError):
        return reject("invalid_or_unreplayable_goal_contract")


def audit_public_goals(scenes, episodes):
    index = {ep["task_id"]:ep for ep in episodes}
    if len(index) != len(episodes):
        raise ValueError("duplicate_public_goal_episode")
    rows = []
    for scene in scenes:
        sid = scene["task_id"]
        ep = index.get(sid)
        graph = scene["macro_graph"]
        reports = {}
        if (ep is None or ep.get("question") != scene["question"]
                or not ep.get("trajectory") or ep["trajectory"][-1].get("action") != "complete"):
            rows.append({"scene_id":sid,"status":"episode_missing_or_incomplete"})
            continue
        delegates = [s for s in ep["trajectory"] if s.get("action")=="delegate_task"]
        waves = graph["reference_waves"]
        if (len(delegates) not in {len(waves), len(waves)-1}
                or len(delegates)+1 != len(ep["trajectory"])
                or (len(delegates)==len(waves)-1 and waves[-1]!=[graph["terminal_task_id"]])):
            rows.append({"scene_id":sid,"status":"episode_wave_alignment_failed"})
            continue
        for ordinal,(wave, step) in enumerate(zip(waves,delegates),1):
            batch = (step.get("result") or {}).get("subtask_results",[])
            if step.get("attempt")!=ordinal or len(wave)!=len(batch):
                break
            for pid,report in zip(wave,batch):
                reports[pid] = report
        else:
            proof = replay_public_goal(scene,reports)
            rows.append({"scene_id":sid,**proof})
            continue
        rows.append({"scene_id":sid,"status":"episode_wave_alignment_failed"})
    return {"counts":dict(Counter(r["status"] for r in rows)),
            "main_local_recommended":sum(bool(r.get("main_local_recommended")) for r in rows),
            "by_scene":rows,
            "limits":"Complete closed public Result sets only; eligibility is not a scheduling requirement."}
