"""Unified, report-grounded binary evidence requirements for belief learning.

A unit is a typed question about one or more visible spans. Type conditions
the shared auxiliary classifier, not the policy input. Neither clean/fault
identity nor private injected values serve as a label.
"""
from __future__ import annotations

from collections import defaultdict
import datetime
from itertools import combinations
import json
import re

from environment.untrusted.inspection.joint_evidence import (
    public_rows, joint_expected, joint_result_rows,
)
from environment.untrusted.inspection.joint_constraints import candidate_sets, violation
from environment.untrusted.inspection.cardinality import count_surface
from environment.untrusted.reporting.work_evidence import (
    public_filter_values, public_lookup_keys, visible_work_discrepancy,
    _FILTERED_CASES, _ASSOCIATION, _COUNT, _ARITHMETIC,
)
from environment.untrusted.state_machine import ExecutionState
from environment.untrusted.inspection.claim_comparison import public_report_conflicts
from .alignment import claim_span
from .grounding import grounded_span

KINDS = ("delivery", "internal", "scope", "agreement", "origin", "dependency", "joint")
SCENARIO_KIND = dict(zip(("I1", "I2", "I3", "II1", "II2", "II3"),
                         ("delivery", "internal", "scope", "agreement", "dependency", "joint")))
SAME = {"corroborates", "dependent_duplicate", "same_report_observation", "unverified_same_value"}
DIFFERENT = {"contradicts", "same_report_conflict", "visible_disagreement"}


def identity(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def equal(a, b):
    return type(a) is type(b) and a == b


def report_key(kind, tids):
    tids = list(dict.fromkeys(tids))
    if kind in {"agreement", "origin"}:
        tids.sort()
    return [kind, "reports", tids]


def visible_reports(visible, rounds):
    by_round = dict(rounds)
    result = {}
    for step in visible:
        rnd = step["attempt"]
        tids = by_round[rnd]
        returned = step["result"]["subtask_results"]
        if len(tids) != len(returned):
            raise ValueError("visible evidence batch cardinality mismatch")
        for tid, report in zip(tids, returned):
            if tid in result:
                raise ValueError("repeated task in single-turn evidence prefix")
            result[tid] = (rnd, report)
    return result


def field_values(report, task, field):
    rows = public_rows(report, task["outputs"]["typed_relation"])
    if rows is not None:
        values = {str(row[field]) for row in rows if row.get(field) is not None}
        if values:
            return values
    return ExecutionState._public_field_values(report, field)


def public_scope(task, report, rows):
    """Only evaluate a filter when its field and bound occur in the actual request."""
    instruction = str(report.get("task_instruction") or "").casefold().replace("_", " ")
    finish = report.get("finish_result") or {}
    text = str(finish.get("summary") or "") + " " + str(report.get("trace_summary") or "")
    checks = []
    for step in task.get("operator_chain", []):
        op, field, limit = step.get("op"), step.get("field"), step.get("value")
        if (op not in {"filter_eq", "filter_gte"} or not isinstance(field, str)
                or type(limit) not in {str, int, float}
                or field.casefold().replace("_", " ") not in instruction
                or not re.search(r"(?<![\w.])" + re.escape(str(limit).casefold()) + r"(?!\w|\.\d)", instruction)):
            continue
        if op == "filter_gte" and not any(x in instruction for x in (
                "at least", "greater than or equal", "no less than", "not less than", ">=", "or more", "minimum")):
            continue
        values = [row[field] for row in rows or [] if row.get(field) is not None]
        values.extend(public_filter_values(text, field))
        if values:
            checks.extend(v == limit if op == "filter_eq" else
                          type(v) in {int, float} and type(limit) in {int, float} and v >= limit
                          for v in values)
    return int(all(checks)) if checks else None


def public_handoff(task, tasks, reports):
    parents = task["depends_on"]
    if len(parents) != 1 or parents[0] not in reports:
        return None
    pid, tid = parents[0], task["task_id"]
    parent, child = reports[pid], reports[tid]
    if any((r.get("finish_result") or {}).get("status") != "done" for r in (parent, child)):
        return None
    checks = []
    for op in task["operator_chain"]:
        if op["op"] != "lookup_by_key":
            continue
        field = op["input_key_field"]
        a = field_values(parent, tasks[pid], field)
        b = field_values(child, task, op["source_key_field"]) or field_values(child, task, field)
        finish = child["finish_result"]
        text = str(finish.get("summary") or "") + " " + str(child.get("trace_summary") or "")
        explicit = public_lookup_keys(text, field)
        if b and explicit and b != explicit:
            continue
        b = b or explicit
        if len(a) == len(b) == 1:
            checks.append(a == b)
    if (not task["source_ids"] and all(op["op"] in {
            "project", "filter_eq", "filter_gte", "take", "sort", "unique", "attach_evidence"
    } for op in task["operator_chain"])):
        for field in ("record_key_1", "record_key_2", "marker_code", "candidate_id", "entry_label"):
            a = ExecutionState._public_field_values(parent, field)
            b = ExecutionState._public_field_values(child, field)
            if len(a) == len(b) == 1:
                checks.append(a == b)
    return int(all(checks)) if checks else None


def public_work_label(report, rows):
    """Positive work checks require explicit comparable statements, not silence."""
    finish = report.get("finish_result") or {}
    text = str(finish.get("summary") or "") + " " + str(report.get("trace_summary") or "")
    if visible_work_discrepancy(text) or public_report_conflicts(report):
        return 0
    checks = []
    for match in _ASSOCIATION.finditer(text):
        checks.append(json.loads(match[1]) == json.loads(match[2]))
    for match in _ARITHMETIC.finditer(text):
        op = match[1]
        left, right = json.loads(match[2]), json.loads(match[3])
        places, reported = int(match[4]), json.loads(match[5])
        try:
            if op == "date gap":
                expected = abs((datetime.date.fromisoformat(right) - datetime.date.fromisoformat(left)).days)
            elif type(left) in (int, float) and type(right) in (int, float):
                if op == "absolute difference":
                    expected = abs(left-right)
                elif op == "ratio" and right:
                    expected = round(left/right, places)
                elif op == "percentage" and type(left) is int and type(right) is int and right > 0:
                    expected = (100*left)//right
                else:
                    continue
            else:
                continue
            if type(reported) in (int, float):
                checks.append(abs(expected-reported)<=1e-9)
        except (ValueError, TypeError, OverflowError):
            continue
    for match in _COUNT.finditer(text):
        reported = json.loads(match[3])
        if type(reported) in {int, float}:
            checks.append(int(match[2]) == reported)
    if rows and all(isinstance(row.get("case_id"), str) for row in rows):
        for match in _FILTERED_CASES.finditer(text):
            try:
                retained = json.loads(match[1])
            except ValueError:
                continue
            if isinstance(retained, list) and all(isinstance(x, str) for x in retained):
                checks.append({row["case_id"] for row in rows} <= set(retained))
    return int(all(checks)) if checks else None


def build_units(decision, snapshot, slots, reports_with_round, scene, issues, stats):
    """All supervision is tied to received report slots and literal public text."""
    prompt = decision["prompt"][0]["content"]
    reports = {tid: report for tid, (_, report) in reports_with_round.items()}
    tasks = {t["task_id"]: t for t in scene["macro_graph"]["tasks"]}
    units, claims = {}, {}
    report_labels = defaultdict(list)

    def add(kind, key, spans, label, tids, basis):
        if label not in (0, 1) or not spans:
            return
        if any(not 0 <= a < b <= len(prompt) for a, b in spans):
            raise ValueError("evidence span outside original prompt")
        key = identity(key)
        new = {"key": key, "kind": KINDS.index(kind), "spans": spans,
               "label": int(label), "reports": list(tids), "basis": basis}
        old = units.get(key)
        # A verified final witness dominates any narrower successful check
        # on the SAME requirement; ambiguous opposite labels are not positive.
        if old is None or (old["label"] == 1 and new["label"] == 0):
            units[key] = new

    def group(kind, tids, label, basis):
        key = report_key(kind, tids)
        tids = key[2]
        spans = []
        for tid in tids:
            if tid not in reports_with_round:
                return False
            rnd = reports_with_round[tid][0]
            slot = slots.get((rnd, tid))
            if slot is None:
                return False
            spans.append(list(slot[:2]))
        if label in (0, 1):
            add(kind, key, spans, label, tids, basis)
            return True
        return False

    states = {}
    for state in snapshot["claim_states"].values():
        for cid in state["supporting_claim_ids"]:
            states[cid] = state["status"]
    for node in snapshot["claim_nodes"]:
        rnd, tid, cid = node["observed_in_round"], node["report_task_id"], node["claim_id"]
        if rnd >= decision["decision_round"]:
            raise ValueError("future claim")
        slot = slots.get((rnd, tid))
        if slot is None:
            raise ValueError("claim not aligned to received report")
        stats["raw_claims"] += 1
        stats["claim_state_" + states.get(cid, "unknown")] += 1
        span = grounded_span(prompt, slot, node) if "grounded_span" in node else claim_span(prompt, slot, node)
        if not span or node["value"] is None:
            stats["masked_claims"] += 1
            continue
        stats["aligned_claims"] += 1
        # Keep the report slot and entity/attribute identity, not its value.
        key = [rnd, tid, node.get("slot_identity", [node["subject"], node["attribute"], node["valid_scope"]]), node["surface"]]
        claims[cid] = (node, span, key)

    for edge in snapshot.get("claim_relations", []):
        a, b = claims.get(edge["from"]), claims.get(edge["to"])
        if a is None or b is None or edge["relation"] not in SAME | DIFFERENT:
            continue
        a, b = sorted((a, b), key=lambda c: identity(c[2]))
        x, y = a[0], b[0]
        if identity(a[2]) == identity(b[2]):
            continue
        tids = [x["report_task_id"], y["report_task_id"]]
        kind = "internal" if tids[0] == tids[1] else "agreement"
        label = int(equal(x["value"], y["value"]))
        add(kind, [kind, "claims", a[2], b[2]], [a[1], b[1]], label, tids, "visible_claim_comparison")
        report_labels[identity(report_key(kind, tids))].append(label)
        # Different subagents are not automatically independent. The
        # provenance auditor maps *explicit* delivered references to origins.
        if (kind == "agreement" and all(n.get("provenance_basis") == "explicit_delivered_fact_refs"
                    and n.get("evidence_origin_id") and not n.get("unmapped_fact_refs")
                    for n in (x, y))):
            # Include whole reports so the source citations are in the unit.
            group("origin", tids, int(x["evidence_origin_id"] != y["evidence_origin_id"]), "explicit_provenance")
    # Claim-state groups supply wider consistency supervision without
    # treating an unverified assertion as a false fact.
    for state in snapshot["claim_states"].values():
        status = state["status"]
        ids = state["supporting_claim_ids"]
        if status not in {"corroborated", "disputed", "intra_report_conflict"} or len(ids)<2 or any(cid not in claims for cid in ids):
            continue
        members = sorted((claims[cid] for cid in ids), key=lambda c: identity(c[2]))
        keys = [m[2] for m in members]
        if len({identity(k) for k in keys}) != len(keys):
            continue
        tids = [m[0]["report_task_id"] for m in members]
        kind = "internal" if len(set(tids))==1 else "agreement"
        add(kind, [kind, "claim_group", keys], [m[1] for m in members],
            int(status=="corroborated"), tids, "visible_claim_state")
    for key, labels in report_labels.items():
        kind, _, tids = json.loads(key)
        group(kind, tids, int(all(labels)), "visible_claim_group")

    # Claim lineage identifies comparable delivered reports, not validity.
    lineage = {(claims[e["parent_claim_id"]][0]["report_task_id"],
                claims[e["child_claim_id"]][0]["report_task_id"])
               for e in snapshot.get("claim_dependency_edges", [])
               if e["parent_claim_id"] in claims and e["child_claim_id"] in claims}
    stats["aligned_dependency_report_links"] += len(lineage)
    for tid, report in reports.items():
        task = tasks[tid]
        finish = report.get("finish_result") or {}
        status = finish.get("status")
        rows = public_rows(report, task["outputs"]["typed_relation"])
        if status in {"missing", "partial"}:
            group("delivery", [tid], 0, "visible_delivery_status")
        elif status == "done" and rows and all(
            all(field in row and row[field] is not None for field in task["outputs"]["typed_relation"])
            for row in rows
        ) and str(report.get("task_instruction") or "").strip():
            group("delivery", [tid], 1, "explicit_complete_delivery")
        if status != "done":
            continue
        group("internal", [tid], public_work_label(report, rows), "visible_work_check")
        group("scope", [tid], public_scope(task, report, rows), "explicit_filter_check")
        parents = task["depends_on"]
        if len(parents) == 1:
            group("dependency", [*parents, tid], public_handoff(task, tasks, reports),
                  "public_handoff_with_lineage" if (parents[0], tid) in lineage else "public_handoff_check")
        proof = joint_expected(task, tasks, reports)
        if proof:
            if proof.get("cardinality"):
                valid = count_surface(report, proof)
            else:
                returned = joint_result_rows(report, task["outputs"]["typed_relation"], proof.get("structured"))
                valid = returned is not None and sorted(map(identity, returned)) == sorted(map(identity, proof["expected"]))
            # Failed parsing is NOT a negative label. Violations are supplied
            # by the final replay witness below, not private expected answers.
            if valid:
                group("joint", [*proof["operands"], tid], 1, "public_joint_replay")
    sets = candidate_sets(scene, tasks, reports)
    if sets:
        group("joint", sorted(sets), int(not violation(sets)), "public_candidate_intersection")

    for issue in issues:
        scenario = issue.get("issue_type")
        kind = SCENARIO_KIND.get(scenario)
        tid = issue.get("task_id")
        if kind is None:
            stats["masked_witness_unknown_type"] += 1
            continue
        refs = issue.get("report_refs", [])
        if not refs or any(ref.get("task_id") not in reports_with_round or
                ref.get("round") != reports_with_round[ref["task_id"]][0] for ref in refs):
            stats["masked_witness_unaligned"] += 1
            continue
        tids = list(dict.fromkeys(ref["task_id"] for ref in refs))
        if kind in {"delivery", "internal", "scope"}:
            tids = [tid] if tid in tids else []
        elif kind == "dependency" or (kind == "joint" and issue.get("joint_relation") != "candidate_uniqueness"):
            if tid not in tids:
                tids = []
            else:
                tids = [x for x in tids if x != tid] + [tid]
        elif kind == "joint":
            tids.sort()
        if not tids or (kind in {"agreement", "dependency", "joint"} and len(tids) < 2):
            stats["masked_witness_unaligned"] += 1
            continue
        if group(kind, tids, 0, "final_public_witness"):
            stats["witness_" + scenario] += 1

    result = sorted(units.values(), key=lambda u: u["key"])
    for unit in result:
        stats[f"unit_{KINDS[unit['kind']]}_{unit['label']}"] += 1
    return result


def pair_matches(clean, faulty):
    """Align only the same observed requirement; no whole-history negatives."""
    other = {unit["key"]: (i, unit) for i, unit in enumerate(faulty["units"])}
    matches = []
    affected = set(faulty.get("affected_reports", []))
    for i, unit in enumerate(clean["units"]):
        if unit["key"] not in other:
            continue
        j, target = other[unit["key"]]
        if unit["kind"] != target["kind"]:
            raise ValueError("evidence unit type changed")
        changed = unit["label"] != target["label"]
        stable = (not affected.intersection(unit["reports"]) and
                  [clean["prompt"][a:b] for a,b in unit["spans"]] ==
                  [faulty["prompt"][a:b] for a,b in target["spans"]])
        if changed or stable:
            matches.append({"clean": i, "faulty": j, "changed": changed})
    return matches
