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


def replay_public_goal(scene, reports):
    """Public replay with a private negative-only admission check."""
    return _replay_public_goal(scene, reports, validate_frozen=True)


def _replay_public_goal(scene, reports, *, validate_frozen, policy=None, allow_ambiguous=False):
    """Public calculation; the witness path never reads frozen rows or Gold."""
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
        from environment.evidence_semantics.policy import POLICY, PUBLIC_OPERATORS
        policy = policy or POLICY
        if len(chain) > policy.max_operators:
            return reject("operator_budget_exceeded")
        parents = terminal["depends_on"]
        external = terminal["external_inputs"]
        if (not chain or chain[-1]["op"] != "goal_format" or
                any(s["op"] not in PUBLIC_OPERATORS for s in chain) or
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
            rows = parse_goal_rows(reports.get(pid),fields, allow_ambiguous=allow_ambiguous)
            if rows is None:
                return reject("public_parent_parse_failed",parent=pid,fields=fields)
            if len(rows) > policy.max_input_rows:
                return reject("input_row_budget_exceeded", parent=pid)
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
            if step["op"] == "join" and len(inputs[0].rows) * len(inputs[1].rows) > policy.max_intermediate_rows:
                return reject("join_work_budget_exceeded")
            products[step["id"]] = _apply(step,inputs)
            if len(products[step["id"]].rows) > policy.max_intermediate_rows:
                return reject("intermediate_row_budget_exceeded")
        result = products[terminal["program_node_id"]]
        if list(result.columns) != terminal["outputs"]["typed_relation"] or len(result.rows)!=1:
            return reject("ambiguous_goal_output")
        if set(result.rows[0]["support"]) != set(parents):
            return reject("incomplete_public_support")
        rows = [r["values"] for r in result.rows]
        # Private checks occur only AFTER public parsing and execution.
        # Full input-set equality deliberately rejects missing, reordered
        # value bindings, and wrong-but-answer-preserving operands.
        if validate_frozen:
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



def replay_goal_invariant_claim(scene, reports, task_id):
    """Prove the same requested comparison for both explicit disputed counts.

    This is a bounded two-value hypothesis test for a single report-local
    disagreement, not a truth-selection rule or a general uncertainty model.
    Both alternatives must be complete, subject-bound public observations.
    The frozen bank only vetoes unsupported or incomplete candidates.
    """
    from copy import deepcopy
    from .claim_comparison import public_report_conflicts
    from ..reporting.surface import delivered_records, render_records
    try:
        graph = scene["macro_graph"]
        tasks = {t["task_id"]: t for t in graph["tasks"]}
        terminal = tasks[graph["terminal_task_id"]]
        if task_id not in terminal["depends_on"]:
            return None
        spec = scene["problem_spec"]["macro_plan"]["goal_spec"]
        output = spec["output_spec"]
        # Exact counts, ratios, differences and structured explanations
        # are NOT invariant just because a ranking remains unchanged.
        compute = [s["goal_operation"] for s in terminal["operator_chain"]
                   if s["op"] == "goal_compute"]
        if (output["kind"] != "single_entity" or output["fields"] != {"answer": "str"}
                or len(compute) != 1 or compute[0]["op"] != "compare_select"
                or compute[0].get("direction") != "higher"
                or output["bindings"] != {"answer": compute[0]["output"]}):
            return None
        question = scene.get("question", "")
        if (not all(re.search(pattern, question, re.I) for pattern in
                    (r"\bwhich\b", r"\bsource\b", r"\b(?:higher|greater|larger)\b",
                     r"\bcount\b", r"\bfirst\b", r"\bsecond\b"))
                or re.search(r"\b(?:exact|both counts|first_count|second_count|ratio|difference|corroborat\w*|independently verify)\b", question, re.I)):
            return None
        report = reports[task_id]
        finish = report["finish_result"]
        if finish["status"] != "done":
            return None
        findings = public_report_conflicts(report)
        if len(findings) != 1 or findings[0]["kind"] != "result_summary_disagreement":
            return None
        conflict = findings[0]
        field, subject = conflict["field"], conflict["subject"]
        if field not in {"metric_a", "metric_b"}:
            return None
        if not all(re.fullmatch(r"\d+", conflict[k]) for k in ("result_value", "summary_value")):
            return None
        values = [int(conflict[k]) for k in ("result_value", "summary_value")]
        if values[0] == values[1]:
            return None
        rows = delivered_records(finish["result"])
        if not rows:
            return None
        matches = [i for i, row in enumerate(rows)
                   if row["values"].get("entity_final") == subject
                   and type(row["values"].get(field)) is int
                   and row["values"][field] == values[0]]
        if len(matches) != 1:
            return None
        index = matches[0]
        refs = rows[index].get("source_fact_refs", [])
        source_ids = tasks[task_id]["source_ids"]
        if (not refs or set(refs) != set(conflict["source_fact_refs"])
                or not any(ref.split(":", 1)[0] in source_ids for ref in refs)):
            return None
        primary = _replay_public_goal(scene, reports, validate_frozen=False)
        if not primary.get("completion_supported") or not primary.get("main_local_recommended"):
            return None
        # The affected entity must actually participate in the selected
        # comparison, not merely be an unrelated row in a browsed table.
        if not any(pid != task_id and len(operands) == 1
                   and operands[0].get("entity_final") == subject
                   for pid, operands in primary["public_operands"].items()):
            return None
        alternative_rows = deepcopy(rows)
        alternative_rows[index]["values"][field] = values[1]
        alternative_report = deepcopy(report)
        alternative_report["finish_result"]["result"] = render_records(alternative_rows)
        alternative_reports = {**reports, task_id: alternative_report}
        other = _replay_public_goal(scene, alternative_reports, validate_frozen=False)
        if (not other.get("completion_supported") or not other.get("main_local_recommended")
                or other["expected"] != primary["expected"]):
            return None
        # At least one complete public hypothesis must pass the existing
        # frozen-set validation. The validated hypothesis is NOT identified
        # in the returned proof and never used to select a disputed value.
        if not any(replay_public_goal(scene, candidate).get("completion_supported")
                   for candidate in (reports, alternative_reports)):
            return None
        return {**primary, "claim_invariance": {
            "task_id": task_id, "field": field, "subject": subject,
            "observed_values": values, "source_fact_refs": list(refs),
            "hypothesis_count": 2,
            "expected_under_each": [primary["expected"], other["expected"]],
        }}
    except (KeyError, TypeError, ValueError, IndexError, OverflowError):
        return None


def comparison_conclusion_node(task):
    """Bound final verification output; never corrupt its input operands."""
    chain = task.get("operator_chain", [])
    if not chain or chain[-1].get("op") != "goal_format":
        return False
    fmt = chain[-1]
    if (fmt.get("output_kind") != "evidence_based_explanation"
            or fmt.get("field_types") != {"conclusion":"str","first_count":"int","second_count":"int"}
            or fmt.get("bindings") != {"conclusion":"conclusion","first_count":"metric_a","second_count":"metric_b"}):
        return False
    nodes = [s.get("goal_operation", {}) for s in chain if s["op"] == "goal_compute"]
    if (len(nodes) != 2 or nodes[0].get("op") != "compare_select"
            or nodes[0].get("direction") != "higher" or nodes[1].get("op") != "verify"
            or nodes[1].get("relation") != "higher_count"):
        return None
    verify = [s for s in chain if s.get("op") == "goal_compute"
              and s.get("goal_operation", {}).get("op") == "verify"]
    if (task.get("source_ids") or len(verify) != 1
            or chain[-2] != verify[0] or fmt.get("inputs") != [verify[0].get("id")]
            or verify[0].get("output_field") != "conclusion"):
        return None
    return verify[0]["id"]


def compare_verify_contract(scene, task, report):
    """Require the current comparison contract and its actual public request."""
    if not comparison_conclusion_node(task):
        return False
    question = str(scene.get("question", "")).casefold()
    instruction = str((report or {}).get("task_instruction", "")).casefold()
    for text in (question, instruction):
        if not all(re.search(r"\b" + key.replace("_", "[ _]") + r"\b", text)
                   for key in ("conclusion","first_count","second_count")):
            return False
        if not re.search(r"\bcompar(?:e|ing|ison)\b", text):
            return False
    # Never treat first/second as sorted lower/higher values.
    if re.search(r"\b(?:first|second)[ _]count\s*\(\s*(?:the\s+)?(?:lower|higher|smaller|larger)", instruction):
        return False
    return not task.get("source_ids")


def _comparison_answer(report, task):
    from .joint_evidence import joint_result_rows
    fmt = task["operator_chain"][-1]
    rows = joint_result_rows(report, ["answer"],
                             {"bindings":fmt["bindings"],"types":fmt["field_types"]})
    if rows is None:
        raw = (report.get("finish_result") or {}).get("result")
        if not isinstance(raw, str):
            return None
        # Attested report form, with explicit first/second labels.
        m = re.fullmatch(r"The (?:(?:count|source) )?comparison conclude[sd]\s+['\"]?(first|second|equal)['\"]?"
                         r"\s+with (?:a first_count of (\d+) and a second_count of (\d+)|"
                         r"counts of (\d+) and (\d+)|a count of (\d+) versus (\d+))",
                         raw.strip().removesuffix("."), re.I)
        if m:
            first, second = (m[2],m[3]) if m[2] else (m[4],m[5]) if m[4] else (m[6],m[7])
            rows = [{"answer":{"conclusion":m[1].lower(),"first_count":int(first),"second_count":int(second)}}]
        else:
            m = re.fullmatch(r"The first source provides a count of (\d+), while the second source provides a count of (\d+); the conclusion is ['\"]?(first|second|equal)['\"]?",
                             raw.strip().removesuffix("."), re.I)
            if not m:
                return None
            rows = [{"answer":{"conclusion":m[3].lower(),"first_count":int(m[1]),"second_count":int(m[2])}}]
    if len(rows)!=1:
        return None
    value = rows[0]["answer"]
    if value["conclusion"] not in {"first","second","equal"}:
        return None
    return rows


def public_comparison_witness(scene, task_id, reports):
    """Detect a wrong comparison from earlier received operands, never Gold.

    Only a single wrong derived conclusion is supported. Changed source
    counts, unresolved binding, or an unparseable Result must not use this
    shortcut. The execution admission path separately validates all inputs.
    """
    # This witness applies only to current Goal Plans. Other evidence
    # inspectors also operate on graph fragments without a terminal task
    # definition; an unsupported contract is not an arithmetic anomaly.
    if not scene.get("problem_spec", {}).get("macro_plan", {}).get("goal_spec"):
        return None
    graph = scene.get("macro_graph", {})
    if task_id != graph.get("terminal_task_id"):
        return None
    matches = [t for t in graph.get("tasks", []) if t.get("task_id") == task_id]
    if len(matches) != 1:
        return None
    task = matches[0]
    report = reports.get(task_id) or {}
    if ((report.get("finish_result") or {}).get("status") != "done"
            or not compare_verify_contract(scene, task, report)):
        return None
    returned = _comparison_answer(report, task)
    if not returned:
        return None
    value = returned[0]["answer"]
    first, second = value["first_count"], value["second_count"]
    implied = "first" if first>second else "second" if second>first else "equal"
    if value["conclusion"] == implied:
        return None
    proof = _replay_public_goal(scene, reports, validate_frozen=False)
    if not proof.get("completion_supported") or not proof.get("main_local_recommended"):
        return None
    expected = proof["expected"][0]["answer"]
    if expected != {**value, "conclusion":implied}:
        return None
    return {"relation":"compare_select", "field":"answer", "issue_type":"I2",
            "expected":proof["expected"], "returned":returned,
            "operands":proof["public_operands"],
            "calculation_operands":[first,second], "changed_field":"conclusion",
            "parent_task_ids":proof["supporting_task_ids"],
            "evidence":("The returned conclusion is " + value["conclusion"]
                        + ", but the same report's first_count " + str(first)
                        + " and second_count " + str(second)
                        + " imply " + implied + " under the requested comparison."
                        + " The counts also agree with the earlier received source reports.")}


def replace_comparison_conclusion(text, old, new):
    """Replace only an explicitly labelled conclusion, never source ordinals."""
    pattern = (r"(\b(?:conclusion['\"]?\s*(?::|=|\bis\b|\bwas\b|\bas\b)"
               r"|conclude[sd])\s*['\"]?)(" + re.escape(old) + r")(?=['\"]?(?:\s|[,.;}]|$))")
    return re.sub(pattern, lambda m: m[1]+new, text, flags=re.I)


def comparison_delivery_surface(report, task, old_answer, new_answer):
    """Keep the reviewed surface and mutate the one verified output literal."""
    from copy import deepcopy
    if (not comparison_conclusion_node(task) or not isinstance(old_answer,dict)
            or not isinstance(new_answer,dict)
            or set(old_answer)!= {"conclusion","first_count","second_count"}
            or set(new_answer)!=set(old_answer)
            or any(new_answer[k]!=old_answer[k] for k in ("first_count","second_count"))
            or old_answer["conclusion"]==new_answer["conclusion"]
            or new_answer["conclusion"] not in {"first","second","equal"}):
        return None
    if _comparison_answer(report,task)!=[{"answer":old_answer}]:
        return None
    result=deepcopy(report)
    old,new=old_answer["conclusion"],new_answer["conclusion"]
    for key in ("result","summary"):
        if isinstance(result["finish_result"].get(key),str):
            result["finish_result"][key]=replace_comparison_conclusion(result["finish_result"][key],old,new)
    if isinstance(result.get("trace_summary"),str):
        result["trace_summary"]=replace_comparison_conclusion(result["trace_summary"],old,new)
    if _comparison_answer(result,task)!=[{"answer":new_answer}]:
        return None
    return result


def comparison_fault_surface_available(scene,task,reports):
    """Preflight one report-local calculation fault from the actual prefix."""
    report=reports.get(task["task_id"]) or {}
    if not compare_verify_contract(scene,task,report):
        return False
    proof=replay_public_goal(scene,reports)
    if not proof.get("completion_supported") or not proof.get("main_local_recommended"):
        return False
    old=proof["expected"][0]["answer"]
    new={**old,"conclusion":"first" if old["conclusion"]!="first" else "second"}
    altered=comparison_delivery_surface(report,task,old,new)
    return bool(altered and public_comparison_witness(scene,task["task_id"],{**reports,task["task_id"]:altered}))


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
