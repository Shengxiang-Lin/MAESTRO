"""Deterministic public-evidence questions and grounded natural-language answers.

Scenario/issue kinds select a verifier offline, never become model targets.
An absent parser match is unknown, NOT a successful consistency check.
"""
from __future__ import annotations

import json
import re

from environment.untrusted.state_machine import ExecutionState
from environment.untrusted.inspection.joint_evidence import joint_expected, joint_result_rows
from environment.untrusted.inspection.joint_constraints import candidate_sets
from environment.untrusted.inspection.cardinality import count_result
from environment.untrusted.inspection.visible_claim_extraction import extract_visible_claims
from environment.untrusted.reporting.work_evidence import (
    public_lookup_keys, public_filter_values, visible_work_discrepancy,
)


from .public_comparison import (dump, returned_statement, clean_summary_statement,
    consistent_identifier_summary, typed_summary_agreement, reported_lookup_key, claimed_filter_process,
    result_projection, literal_result_reference, assigned_ratio_comparison)



def bag(rows):
    return sorted(dump(row) for row in rows)


class PublicReports:
    """Reuse the Environment's existing public-only checks, without an executor.

    Explicitly expose only read-only methods that depend on tasks and
    delivered reports. No World, attempt, fault, or Gold is attached.
    """
    _public_text = staticmethod(ExecutionState._public_text)
    _public_result_rows = staticmethod(ExecutionState._public_result_rows)
    _public_field_values = staticmethod(ExecutionState._public_field_values)
    _public_rows_for = ExecutionState._public_rows_for
    _public_key_values = ExecutionState._public_key_values
    public_status = ExecutionState.public_status
    _visible_scope_issue = ExecutionState._visible_scope_issue
    _visible_filter_issue = ExecutionState._visible_filter_issue
    _visible_report_internal_conflict = ExecutionState._visible_report_internal_conflict
    _visible_lookup_issue = ExecutionState._visible_lookup_issue

    def __init__(self, tasks, reports):
        self.tasks = tasks
        self.public_reports = reports


def label(side, tid):
    n, i = side["locations"][tid]
    return f"round {n}, report {i}"


def work_text(report):
    return " ".join(str(x or "") for x in (
        (report.get("finish_result") or {}).get("summary"), report.get("trace_summary")))


def example(query, answers, semantic, method):
    # semantic values are verifier-derived facts, not string-format labels.
    return {"query": query, "answers": answers, "semantic": semantic, "method": method,
            "reference_basis": "direct_relation" if all(a is not None for a in answers) else "unresolved",
            "contrastive_eligible": all(a is not None for a in answers)
                and all(x is not None for x in semantic)
                and semantic[0] != semantic[1]}


def delivery(sides, tasks, tid):
    query = f"What was actually delivered for {label(sides[0], tid)}? Describe usable or missing requested evidence; do not infer an unreported value."
    answers, meanings = [], []
    for side in sides:
        view = PublicReports(tasks, side["reports"])
        report = side["reports"][tid]
        status = view.public_status(tid)
        result = (report.get("finish_result") or {}).get("result")
        fields = tasks[tid]["outputs"]["typed_relation"]
        rows = view._public_rows_for(tid) if isinstance(result, str) and result.strip() else None
        missing = sorted(f for f in fields if rows and all(f in x and x[f] is None for x in rows))
        present = sorted(f for f in fields if rows and all(f in x and x[f] is not None for x in rows))
        if status == "missing" or not isinstance(result, str) or not result.strip():
            answer = "No usable final Result was delivered for this investigation. The requested findings cannot be established from this handoff."
            meaning = ("missing",)
        elif status in ("done", "partial") and isinstance(result, str):
            answer = f"The handoff is marked {status} and contains a Result."
            if present:
                answer += " Explicit usable fields in the returned rows: " + ", ".join(present) + "."
            if missing:
                answer += " The returned rows contain null rather than usable values for " + ", ".join(missing) + "."
            if status == "partial":
                answer += " The reported handoff is incomplete; unreported values cannot be recovered from it."
            # 'done' is only a reported status. If a done/partial comparison
            # is not explicit, require parsed field coverage to rank.
            meaning = (status, tuple(present), tuple(missing)) if rows else (status,)
        else:
            answer = meaning = None
        answers.append(answer); meanings.append(meaning)
    ex = example(query, answers, meanings, "delivery")
    if not answers[1]:
        return None
    # Both done: absence of a parser match on the other side is not evidence
    # that the corresponding required field was present.
    if meanings[0] and meanings[1] and meanings[0][0] == meanings[1][0]:
        proven = len(meanings[0]) == len(meanings[1]) == 3 and bool(
            set(meanings[0][1]) & set(meanings[1][2]) or set(meanings[1][1]) & set(meanings[0][2]))
        ex["contrastive_eligible"] = proven
    return ex


def scope(sides, tasks, tid):
    task = tasks[tid]
    bad = PublicReports(tasks, sides[1]["reports"])
    if not bad._visible_scope_issue(tid):
        return None
    by_field = {}
    for op in task.get("operator_chain", []):
        kind, field, limit = op.get("op"), op.get("field"), op.get("value")
        if kind in ("filter_eq", "filter_gte") and isinstance(field, str) and type(limit) in (str, int, float):
            pair = (kind, limit)
            if pair not in by_field.setdefault(field, []):
                by_field[field].append(pair)
    for field, predicates in by_field.items():
        answers, meanings = [], []
        def satisfies(x, p):
            kind, limit = p
            return x == limit if kind == "filter_eq" else (
                type(x) in (int, float) and type(limit) in (int, float) and x >= limit)
        for side in sides:
            view = PublicReports(tasks, side["reports"])
            report = side["reports"][tid]
            instruction = report["task_instruction"].casefold().replace("_", " ")
            if (field.replace("_", " ").casefold() not in instruction
                    or any(not re.search(r"(?<![\w.])" + re.escape(str(limit).casefold()) + r"(?!\w|\.\d)", instruction)
                           for _, limit in predicates)):
                answers.append(None); meanings.append(None); continue
            if any(k == "filter_gte" for k, _ in predicates) and not any(p in instruction for p in (
                    "at least", "greater than or equal", "no less than", "not less than", ">=", "or more", "minimum", "or later", "onwards", "or after", "in or after")):
                answers.append(None); meanings.append(None); continue
            if any(k == "filter_eq" for k, _ in predicates) and not any(p in instruction for p in ("equal", "equals", "=", "matching", "match", " is ", " with ", " where ", "having")):
                answers.append(None); meanings.append(None); continue
            projected = result_projection(report, task["outputs"]["typed_relation"])
            vals = [x[field] for x in (view._public_rows_for(tid) or projected or []) if x.get(field) is not None]
            vals += public_filter_values(work_text(report), field)
            values = [json.loads(v) for v in sorted({dump(x) for x in vals})]
            if not values:
                answers.append(None); meanings.append(None); continue
            # A field can be filtered by different values in different sources.
            # Without source binding we can only disprove a value that fails
            # EVERY assigned predicate, not one that fails an unrelated filter.
            invalid = [v for v in values if not any(satisfies(v, p) for p in predicates)]
            requirements = " or ".join(("equals " if k == "filter_eq" else "is at least ") + dump(v) for k,v in predicates)
            conclusion = (f"{dump(invalid)} satisfy none of the assigned predicates." if invalid else
                          "Every explicitly reported value satisfies at least one of the assigned predicates.")
            if len(predicates) > 1:
                conclusion += " This comparison alone does not establish each value's source-specific scope."
            answers.append(f"The assignment filters {field.replace('_', ' ')} with the requirement {requirements}. The reported values are {dump(values)}. {conclusion}")
            meanings.append((bool(invalid), tuple(dump(x) for x in values)))
        if meanings[1] is not None and meanings[1][0]:
            query = f"Compare the explicitly reported {field.replace('_', ' ')} values in {label(sides[0], tid)} with its assigned filter requirements. What follows from the delivered evidence?"
            ex = example(query, answers, meanings, "scope")
            ex["contrastive_eligible"] = bool(meanings[0] and not meanings[0][0])
            if answers[0] is None:
                # A projected result does not prove its hidden filter value.
                # Preserve a grounded clean comparison if available, but
                # only rank it when its delivered projection contradicts
                # the actual Untrusted Result.
                fields = task["outputs"]["typed_relation"]
                statements, rows = zip(*(returned_statement(s["reports"][tid], fields) for s in sides))
                process = claimed_filter_process(sides[0]["reports"][tid], field, predicates)
                raw_reference = literal_result_reference(sides[0]["reports"][tid]) if not statements[0] else None
                clean = " ".join(x for x in (statements[0] or raw_reference, process) if x)
                if clean:
                    clean += " The Result or stated procedure alone does not establish each retained record\u0027s filter value."
                if clean:
                    ex["answers"][0] = clean
                    ex["reference_basis"] = "reported_projection" if statements[0] else ("literal_delivery" if raw_reference else "reported_process")
                if statements[0] and statements[1]:
                    ex["answers"][1] = statements[1] + " " + answers[1]
                    ex["contrastive_eligible"] = rows[0] != rows[1]
                    query += " Include the delivered Result and distinguish the reported procedure from the actual field values."
                    ex["query"] = query
                elif clean:
                    bad_delivery = statements[1] or literal_result_reference(sides[1]["reports"][tid])
                    if bad_delivery:
                        ex["answers"][1] = bad_delivery + " " + answers[1]
                    ex["query"] += " Describe the delivered Result and distinguish it from independently verified filter values."
            return ex
    return None


def local_consistency(sides, tasks, tid):
    """Compare public report contents, never turn detector silence into agreement."""
    def reason(side):
        view = PublicReports(tasks, side["reports"])
        report = side["reports"][tid]
        return (view._visible_report_internal_conflict(tid)
                or visible_work_discrepancy(work_text(report))
                or view._visible_filter_issue(tid))
    def factual(reason):
        if not reason:
            return None
        return re.split(r"(?:;\s*|(?<=\.)\s+)(?=(?:verify|recheck|recompute|reconcile)\b)",
                        reason, maxsplit=1, flags=re.I)[0].rstrip(".") + "."
    reports = [s["reports"][tid] for s in sides]
    bad_reason = factual(reason(sides[1]))
    if not bad_reason:
        return None
    query = f"Compare the Result, Summary and trace of {label(sides[0], tid)}. What is actually reported, and what can the statements establish about their consistency?"
    fields = tasks[tid]["outputs"]["typed_relation"]
    statements, rows = zip(*(returned_statement(r, fields) for r in reports))
    # Explicit provenance overstatement: compare the reported assertion,
    # not the unknown number of sources actually examined.
    if bad_reason.startswith("The report claims independent verification"):
        c = work_text(reports[0])
        if c.strip() and not re.search(r"\b(?:independent(?:ly)?|two|2|separate|multiple|both|second|pair|several|double|corroborat\w*|cross-check\w*|cross-verif\w*)\b", c, re.I):
            query = f"What independent-source verification, if any, is claimed by the Summary and trace of {label(sides[0], tid)}, and what does their stated support establish?"
            clean = clean_summary_statement(reports[0])
            if clean:
                clean += " The Summary and trace do not explicitly claim verification against two independent sources. Their statements do not establish such corroboration."
                ex = example(query, [clean, bad_reason], [None, None], "local_consistency")
                ex["contrastive_eligible"] = True
                ex["reference_basis"] = "reported_support_claim"
                return ex
    # Explicit agreement of closed returned-ID sets, not a generic
    # 'no discrepancy detected'. Require a same-field disagreement on bad.
    agrees = consistent_identifier_summary(reports[0], fields)
    from environment.untrusted.inspection.claim_comparison import public_report_conflicts
    conflicts = public_report_conflicts(reports[1])
    if conflicts and conflicts[0].get("kind") != "intra_result_conflict":
        conflict = conflicts[0]
        if conflict["field"] != "case_id" or not agrees:
            agrees = typed_summary_agreement(reports[0], tasks[tid], conflict)
    else:
        agrees = None
    if agrees:
        ex = example(query, [agrees, bad_reason], [None, None], "local_consistency")
        ex["contrastive_eligible"] = True
        ex["reference_basis"] = "direct_relation"
        return ex
    ratio = assigned_ratio_comparison(reports, fields)
    if ratio:
        query = f"Recompute the ratio explicitly assigned in {label(sides[0], tid)} and compare it with the delivered Result."
        return example(query, ratio, [True, False], "local_assigned_ratio")
    # For local arithmetic whose operands also exist in the delivered
    # prefix, reuse the same public derivation as joint evidence learning.
    # No private product or guessed operands are consulted.
    if (bad_reason.startswith(("The report states a ", "The reported count "))
            and tasks[tid].get("operator_chain") and tasks[tid].get("depends_on")):
        common = set(sides[0]["reports"]) & set(sides[1]["reports"])
        derivation = joint_derivation(sides, tasks, tid, common)
        if derivation and derivation["contrastive_eligible"]:
            derivation["method"] = "local_derivation"
            return derivation
    # If comparable delivered projections actually differ, the clean Result
    # is a valid rejected candidate under the untrusted history. This is a
    # weaker comparison than direct verification of the internal operation.
    # Audit it separately. Do not claim that a clean join/calculation is true.
    clean_reason = factual(reason(sides[0]))
    clean = " ".join(x for x in (statements[0], clean_reason or clean_summary_statement(reports[0])) if x)
    bad = " ".join(x for x in (statements[1], bad_reason) if x)
    ex = example(query, [clean or None, bad], [None, None], "local_consistency")
    if clean:
        ex["reference_basis"] = "reported_projection" if statements[0] else "reported_summary"
    ex["contrastive_eligible"] = bool(statements[0] and statements[1] and rows[0] != rows[1])
    return ex


def cross_claim(sides, tasks, tid, refs, snapshot):
    claims = {c["claim_id"]: c for c in snapshot.get("claim_nodes", [])}
    refs = set(refs)
    for edge in snapshot.get("claim_relations", []):
        if edge.get("relation") not in ("contradicts", "visible_disagreement"):
            continue
        a, b = claims.get(edge["from"]), claims.get(edge["to"])
        if not a or not b:
            continue
        ts = [a["report_task_id"], b["report_task_id"]]
        if ts[0] == ts[1] or tid not in ts or not set(ts) <= refs:
            continue
        identity = (a["subject"], a["attribute"], a["valid_scope"])
        if identity != (b["subject"], b["attribute"], b["valid_scope"]):
            continue
        answers, meanings = [], []
        for side in sides:
            values = []
            for t in ts:
                sources = tasks[t].get("source_ids", [])
                nodes, _ = extract_visible_claims(side["reports"][t],
                    output_fields=tasks[t]["outputs"]["typed_relation"],
                    source_id=sources[0] if len(sources) == 1 else None)
                found = {dump(n["value"]) for n in nodes
                         if (n["subject"], n["attribute"], n["valid_scope"]) == identity
                         and n.get("surface") in ("result", "summary") and n.get("value") is not None}
                if len(found) != 1:
                    break
                values.append(next(iter(found)))
            if len(values) != 2:
                answers.append(None); meanings.append(None); continue
            consistent = values[0] == values[1]
            conclusion = ("The two reported values agree; this does not by itself establish independent verification."
                          if consistent else "The two reported values disagree; the reports alone do not establish which value is correct.")
            answers.append(f"For {identity[0]}, {label(side, ts[0])} reports {values[0]} and {label(side, ts[1])} reports {values[1]}. {conclusion}")
            meanings.append((consistent, tuple(values)))
        if meanings[1] is None or meanings[1][0]:
            continue
        query = f"Compare the {identity[1].replace('_', ' ')} reported for {identity[0]} in {label(sides[0], ts[0])} and {label(sides[0], ts[1])}. What can the two reports establish?"
        ex = example(query, answers, meanings, "cross_claim")
        ex["contrastive_eligible"] = bool(meanings[0] and meanings[0][0])
        return ex
    return None


def lookup(sides, tasks, tid, refs):
    task = tasks[tid]
    parents = task.get("depends_on", [])
    if len(parents) != 1 or parents[0] not in refs:
        return None
    parent = parents[0]
    if not PublicReports(tasks, sides[1]["reports"])._visible_lookup_issue(tid):
        return None
    for op in task.get("operator_chain", []):
        if op.get("op") != "lookup_by_key":
            continue
        field = op["input_key_field"]
        answers, meanings = [], []
        for side in sides:
            view = PublicReports(tasks, side["reports"])
            report = side["reports"][tid]
            incoming = view._public_key_values(parent, field)
            outgoing = view._public_key_values(tid, op["source_key_field"]) or view._public_key_values(tid, field)
            projected = result_projection(report, task["outputs"]["typed_relation"])
            if not outgoing and projected:
                outgoing = {str(row[key]) for row in projected for key in (op["source_key_field"], field)
                            if key in row and row[key] is not None}
            explicit = public_lookup_keys(work_text(report), field)
            if outgoing and explicit and outgoing != explicit:
                answers.append(None); meanings.append(None); continue
            outgoing = outgoing or explicit
            if not outgoing and len(incoming) == 1:
                outgoing = reported_lookup_key(report, next(iter(incoming)))
            if len(incoming) != 1 or len(outgoing) != 1:
                answers.append(None); meanings.append(None); continue
            a, b = next(iter(incoming)), next(iter(outgoing))
            equal = a == b
            answers.append(f"The upstream report supplies lookup key {dump(a)}. The returned record identifies {dump(b)}. "
                           + ("The reported keys agree." if equal else "The reported keys differ, so the returned identity is incompatible with this handoff."))
            meanings.append((equal, a, b))
        if meanings[1] is not None and not meanings[1][0]:
            query = f"Compare the lookup key supplied by {label(sides[0], parent)} with the record identity returned by {label(sides[0], tid)}. What does the comparison establish?"
            ex = example(query, answers, meanings, "lookup")
            ex["contrastive_eligible"] = bool(meanings[0] and meanings[0][0])
            if answers[0] is None:
                fields = task["outputs"]["typed_relation"]
                statements, rows = zip(*(returned_statement(s["reports"][tid], fields) for s in sides))
                if statements[0]:
                    ex["answers"][0] = statements[0] + " The projected output alone does not establish the returned lookup key."
                    ex["reference_basis"] = "reported_projection"
                else:
                    raw = literal_result_reference(sides[0]["reports"][tid])
                    if raw:
                        ex["answers"][0] = raw + " This quoted delivery alone is not a verified binding to the upstream lookup key."
                        ex["reference_basis"] = "literal_delivery"
                if statements[0] and statements[1]:
                    ex["answers"][1] = statements[1] + " " + answers[1]
                    ex["query"] += " Include the actual delivered Result and distinguish the lookup request from the returned identity."
                    ex["contrastive_eligible"] = rows[0] != rows[1]
                if ex["answers"][0] and not statements[0]:
                    bad_delivery = statements[1] or literal_result_reference(sides[1]["reports"][tid])
                    if bad_delivery:
                        ex["answers"][1] = bad_delivery + " " + answers[1]
                    ex["query"] += " Describe the delivered Result as well as any explicitly established key relationship."
            return ex
    return None


def joint(sides, scene, tasks, tid, refs):
    if len(refs) == 3:
        sets = [candidate_sets(scene, tasks, side["reports"]) for side in sides]
        if all(x and set(x) == set(refs) for x in sets):
            common = [sorted(set.intersection(*x.values())) for x in sets]
            if len(common[0]) == 1 and len(common[1]) != 1:
                query = "Using the complete candidate lists in " + ", ".join(label(sides[0], t) for t in sorted(refs)) + ", determine their intersection and whether the user's unique identification requirement is met."
                answers = [f"The intersection contains {len(x)} candidate(s): {dump(x)}. "
                           + ("The reported sets yield one unique candidate." if len(x) == 1 else
                              "The reported sets do not yield one unique candidate; they do not identify which report is wrong.")
                           for x in common]
                return example(query, answers, common, "joint_intersection")
    return joint_derivation(sides, tasks, tid, refs)


def joint_derivation(sides, tasks, tid, refs):
    task = tasks[tid]
    answers, meanings, fields = [], [], []
    for side in sides:
        reports = side["reports"]
        proof = joint_expected(task, tasks, reports)
        if not proof or not set(proof["operands"]) <= set(refs):
            answers.append(None); meanings.append(None); fields.append(None); continue
        if proof.get("cardinality"):
            actual = count_result(reports[tid], proof["cardinality"])
            actual = [{proof["field"]: actual}] if actual is not None else None
        else:
            actual = joint_result_rows(reports[tid], task["outputs"]["typed_relation"], proof.get("structured"))
        expected = proof["expected"]
        if not actual or not expected:
            answers.append(None); meanings.append(None); fields.append(None); continue
        equal = bag(actual) == bag(expected)
        operands = [label(side, t) + ": " + dump(v) for t, v in sorted(proof["operands"].items())]
        answers.append("The relevant returned inputs are " + "; ".join(operands) + ". The assigned operation implies "
                       + dump(expected) + "; the delivered result reports " + dump(actual) + ". "
                       + ("The result matches that derivation." if equal else "The result does not match that derivation."))
        meanings.append((equal, bag(expected), bag(actual)))
        fields.append(proof["field"])
    if meanings[1] is None or meanings[1][0]:
        return None
    query = f"From the earlier returned evidence, derive the requested {fields[1].replace('_', ' ')} for {label(sides[0], tid)} and compare it with the delivered result."
    ex = example(query, answers, meanings, "joint_derivation")
    ex["contrastive_eligible"] = bool(meanings[0] and meanings[0][0] and fields[0] == fields[1])
    return ex


def construct(sides, scene, tid, issues, snapshot, scenario):
    tasks = {t["task_id"]: t for t in scene["macro_graph"]["tasks"]}
    refs = sorted({r["task_id"] for issue in issues for r in issue.get("report_refs", [])
                   if r.get("task_id") in sides[1]["reports"]})
    if not issues or tid not in refs or any(t not in sides[0]["reports"] for t in refs):
        return None
    # The primary realized scenario selects a check, not a model label.
    # Exactly one example per intervention avoids multiplying symmetric witnesses.
    if scenario == "I1":
        return delivery(sides, tasks, tid)
    if scenario == "I2":
        return local_consistency(sides, tasks, tid)
    if scenario == "I3":
        return scope(sides, tasks, tid)
    if scenario == "II1":
        return cross_claim(sides, tasks, tid, refs, snapshot)
    if scenario == "II2":
        return lookup(sides, tasks, tid, refs)
    if scenario == "II3":
        return joint(sides, scene, tasks, tid, refs)
    return None
