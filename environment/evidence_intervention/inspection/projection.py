"""Public, identity-aligned replay of complete multi-column relational handoffs."""
from __future__ import annotations

import json
import re

from environment.task_construction.execution.program_ir import Relation, ProgramError, _apply
from .joint_evidence import _normalized, _has_field
from environment.evidence_semantics.public_records import _label
from environment.evidence_semantics.report_surface import delivered_records


def public_projection_expected(task, tasks, reports):
    """Replay an explicitly assigned source-free relational handoff.

    This narrow multi-column path uses complete structured public rows only.
    The delivered parent row sets, not private WorkProducts, supply operands.
    Complete output records and a simple chain are required. Each output
    row must be supported by every declared parent. Identity alignment of
    the returned records is handled by the shared witness below.
    """
    tid = task["task_id"]
    parents = task.get("depends_on", [])
    external = task.get("external_inputs", [])
    chain = task.get("operator_chain", [])
    fields = task.get("outputs", {}).get("typed_relation", [])
    if (task.get("source_ids") or not parents or len(parents) != len(external)
            or len(set(external)) != len(external) or not chain or len(fields) < 2
            or any(s.get("op") not in {"project", "filter_eq", "filter_gte", "join"}
                   or s.get("rename_fields") for s in chain)):
        return None
    latest = reports.get(tid) or {}
    text = _normalized(latest.get("task_instruction"))
    if (not text or not re.search(r"\b(return|report|project|select|retain|extract)\b", text)
            or not all(_has_field(text, f) for f in fields)):
        return None
    products, operands = {}, {}
    def explicit_rows(key):
        finish = (reports.get(key) or {}).get("finish_result") or {}
        schema = tasks[key]["outputs"]["typed_relation"]
        rows = delivered_records(finish.get("result") or "")
        if (finish.get("status") != "done" or not rows
                or any(set(row["values"]) != set(schema)
                       or any(type(v) not in {str, int, float, bool}
                              for v in row["values"].values()) for row in rows)):
            return None
        result = [row["values"] for row in rows]
        return result if len({json.dumps(row, sort_keys=True) for row in result}) == len(result) else None
    for pid, node in zip(parents, external):
        rows = explicit_rows(pid)
        if rows is None:
            return None
        operands[pid] = rows
        products[node] = Relation(tuple(tasks[pid]["outputs"]["typed_relation"]),
                                  tuple({"values": row, "support": (f"{pid}:{i}",)}
                                        for i, row in enumerate(rows)))
    try:
        for step in chain:
            op = step["op"]
            inputs = [products[node] for node in step["inputs"]]
            if op == "project":
                if not all(_has_field(text, f) for f in step["fields"]):
                    return None
            elif op == "join":
                left, right = (_label(step[k]) for k in ("left_on", "right_on"))
                if (not re.search(r"\b" + re.escape(left) + r"\s*=\s*" + re.escape(right) + r"\b", text)
                        or not re.search(r"\b(match|join|associate|cross-reference)\b", text)):
                    return None
            else:
                from .goal_support import public_filter_clause
                if not public_filter_clause(latest.get("task_instruction"), step):
                    return None
            products[step["id"]] = _apply(step, inputs)
        result = products[task["program_node_id"]]
    except (ProgramError, KeyError, TypeError, ValueError, IndexError):
        return None
    if list(result.columns) != fields or not result.rows:
        return None
    returned = explicit_rows(tid)
    if returned is None or len(returned) != len(result.rows):
        return None
    expected = [row["values"] for row in result.rows]
    # Every declared parent must actually support EACH selected row.
    if any({token.rsplit(":", 1)[0] for token in row["support"]} != set(parents)
           for row in result.rows):
        return None
    return {"expected": expected, "returned": returned, "operands": operands,
            "parent_task_ids": list(parents)}


def _projection_alignment(expected, returned):
    """Align complete closed row sets by retained public identities.

    Only one changed cell is admitted. Do not infer row correspondence
    from array position, a changed identifier, or a duplicate key.
    """
    from .visible_claim_extraction import SUBJECT_FIELDS
    if not expected or len(expected) != len(returned):
        return None
    fields = set(expected[0])
    if any(set(row) != fields for row in [*expected, *returned]):
        return None
    candidates = []
    for field in sorted(fields):
        identity = [key for key in SUBJECT_FIELDS if key in fields and key != field
                    and all(isinstance(row[key], str) and row[key]
                            for row in [*expected, *returned])]
        # A single explicit subject or a compound retained subject key
        # may align rows. Never match on arbitrary values or row order.
        if not identity:
            continue
        def key(row):
            return tuple(row[k] for k in identity)
        original = {key(row): row for row in expected}
        observed = {key(row): row for row in returned}
        if (len(original) != len(expected) or len(observed) != len(returned)
                or original.keys() != observed.keys()):
            continue
        aligned = [observed[key(row)] for row in expected]
        changes = [(index, name) for index, (left, right) in enumerate(zip(expected, aligned))
                   for name in fields
                   if (type(left[name]), left[name]) != (type(right[name]), right[name])]
        if len(changes) == 1 and changes[0][1] == field:
            candidates.append((aligned, field, changes[0][0], identity))
    return candidates[0] if len(candidates) == 1 else None


def public_projection_witness(task, tasks, reports):
    """One changed attribute in a uniquely identified complete row set."""
    proof = public_projection_expected(task, tasks, reports)
    if proof is None:
        return None
    alignment = _projection_alignment(proof["expected"], proof["returned"])
    if alignment is None:
        return None
    aligned, field, changed_index, identity = alignment
    proof["returned"] = aligned
    expected, returned = proof["expected"][changed_index], aligned[changed_index]
    chain = task["operator_chain"]
    filters = [s for s in chain if s["op"] in {"filter_eq", "filter_gte"} and s["field"] == field]
    def violates(step):
        actual = returned[field]
        return (actual != step["value"] if step["op"] == "filter_eq"
                else type(actual) not in {int, float} or actual < step["value"])
    if any(violates(s) for s in filters):
        scenario, kind, relation = "I3", "scope_constraint_mismatch", "filter_projection"
    elif any(s["op"] == "join" for s in chain) and len(task["depends_on"]) >= 2:
        scenario, kind, relation = "II3", "joint_set_incompatibility", "joined_attribute"
    elif len(task["depends_on"]) == 1:
        scenario, kind, relation = "II2", "derived_identifier_disagreement", "projected_attribute"
    else:
        return None
    reason = ("The returned " + field.replace("_", " ") + " is " + str(returned[field])
              + ", but applying the assigned " + relation.replace("_", " ")
              + " to the delivered input records yields " + str(expected[field])
              + " for the same " + identity[0].replace("_", " ") + ".")
    return {**proof, "issue_type": scenario, "kind": kind, "relation": relation,
            "changed_field": field, "identity_fields": identity,
            "changed_row_index": changed_index, "evidence": reason}
