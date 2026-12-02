"""Intervention-only goal impact projection, grounded again in the visible prompt."""
from __future__ import annotations

from .thinking import construct as base_construct
from dataclasses import dataclass
from .thinking_context import (public_sections, public_reports, _report_name, _safe,
                               _literal, anchor_claims, _by_task, REPAIR)
from environment.evidence_intervention.reporting.surface import delivered_records, COMPLETE_ROW_PARTIAL_FIELDS
from environment.evidence_intervention.inspection.claim_comparison import public_report_conflicts
from environment.evidence_intervention.inspection.joint_evidence import public_projection_witness
from environment.evidence_intervention.runtime.evidence_operators import align_claims
from environment.evidence_intervention.inspection.contextual_issues import contextual_issues
from environment.evidence_intervention.inspection.joint_evidence import public_rows
from environment.evidence_intervention.orchestration.action_binding import bind_tasks, mentions_field


def _visible_catalog_witness(reports, issue):
    """Recompute the relation from visible report text, not the impact label."""
    slots = {str(i): {"finish_result": {"status": r["status"],
              "result": r["result"], "summary": r["summary"]}}
             for i, r in enumerate(reports)}
    tasks = {str(i): {"depends_on": [str(j) for j, p in enumerate(reports)
             if p["round"] < r["round"]]} for i, r in enumerate(reports)}
    keys = ("issue_type", "record_key", "subject", "field", "reported_value",
            "relation_implied_value", "affected_fields")
    matches = []
    for i, report in enumerate(reports):
        if report["status"] != "done":
            continue
        for found in contextual_issues(slots, tasks, str(i)):
            if (all(found.get(k) == issue.get(k) for k in keys)
                    and len(found["parent_task_ids"]) == len(issue["parent_task_ids"])):
                matches.append((report, found))
    return matches[0] if len(matches) == 1 else None


@dataclass(frozen=True)
class ImpactWitness:
    """Offline-only, re-anchored anomaly and preserved handoff."""
    evidence: str
    endpoints: tuple  # (public report, affected fields, retained fields, consumer contracts)


def _finish(report):
    return {"finish_result": {k: report[k] for k in ("status", "result", "summary")},
            "task_instruction": report["task"]}


def _records(report):
    rows = delivered_records(report["result"])
    return [r["values"] for r in rows] if rows else None


def _consumer_fields(proof):
    return {f for c in proof.get("direct_consumers", []) for f in c["required_fields"]}


def _endpoint(report, affected, retained, proof):
    affected, retained = set(affected), set(retained)
    if (not affected or not retained or affected & retained
            or not _consumer_fields(proof) <= retained):
        return None
    return (report, affected, retained, tuple(proof.get("direct_consumers", [])))


def _catalog(proof, reports):
    witness = _visible_catalog_witness(reports, proof.get("contextual_issue") or {})
    if witness is None:
        return None
    report, found = witness
    fields = set(proof.get("handoff_fields", []))
    affected = set(found.get("affected_fields", [found["field"]])) | {found["field"]}
    if not fields or not fields - affected:
        return None
    rows = public_rows(_finish(report), sorted(fields))
    if not rows or any(set(r) != fields or any(v is None for v in r.values()) for r in rows):
        return None
    # A native contextual field can also appear in the handoff. Keep
    # the disputed attribute unresolved rather than asserting it is valid.
    endpoint = _endpoint(report, affected, fields - affected, proof)
    if endpoint is None:
        return None
    # For omission there is no implied concrete value. For a relation
    # discrepancy we describe its operands without declaring either claim true.
    evidence = (f"- {_report_name(report)}: {found['subject']} / {found['field']} "
                f"is reported as {_literal(found['reported_value'])}; the visible "
                f"relation indicates {_literal(found['relation_implied_value'])}. "
                "Do not assume the disputed attribute is resolved.")
    return ImpactWitness(evidence, (endpoint,))


def _prior_support(proof, reports, scene):
    """Reuse the same public support validator on the serialized history."""
    from environment.task_construction.execution.field_contract import prior_constraint_support
    from environment.evidence_intervention.inspection.contextual_issues import public_prior_constraint_support
    if scene is None:
        return None
    found=_visible_catalog_witness(reports,proof.get("contextual_issue") or {})
    if not found:
        return None
    child,issue=found
    contract=prior_constraint_support(scene,proof["task_id"],issue["field"])
    if not contract or contract["parent_task_id"]!=proof.get("supporting_task_id"):
        return None
    matches=[]
    for parent in reports:
        if parent["round"]>=child["round"]:
            continue
        support=public_prior_constraint_support(contract,_finish(parent),_finish(child),issue_type=issue["issue_type"])
        if support is not None and support==proof.get("support"):
            matches.append(parent)
    if len(matches)!=1:
        return None
    base=_catalog(proof,reports)
    if base is None:
        return None
    support=proof["support"]
    if issue["issue_type"]=="II1":
        if support["constraint"]["satisfies_constraint"]!=[True,True]:
            return None
        evidence=(f"- {_report_name(child)} reports {support['field']} = {_literal(support['reported_value'])} "
                  f"for {support['subject']}, while {_report_name(matches[0])} reports {_literal(support['value'])}. "
                  "Both satisfy the assigned eligibility condition. The exact attribute remains disputed; "
                  "the qualifying event and required handoff remain supported.")
    else:
        evidence=(f"- {_report_name(child)} omits {support['field']} for {support['subject']}; "
                  f"{_report_name(matches[0])} already returned {_literal(support['value'])} "
                  f"for the same event under the assigned eligibility condition. "
                  "The earlier evidence supports eligibility; the missing repeated assertion is not filled in.")
    return ImpactWitness(evidence,base.endpoints)


def _omission(proof, reports):
    missing, available = set(proof.get("missing_fields", [])), set(proof.get("available_fields", []))
    matches = []
    for r in reports:
        if r["status"] not in {"done", "partial"} or COMPLETE_ROW_PARTIAL_FIELDS not in r["summary"]:
            continue
        rows = _records(r)
        if rows and all(set(v) == missing | available and
                        all(v[f] is None for f in missing) and
                        all(v[f] is not None for f in available) for v in rows):
            matches.append(r)
    if len(matches) != 1:
        return None
    r = matches[0]
    endpoint = _endpoint(r, missing, available, proof)
    if endpoint is None:
        return None
    return ImpactWitness(f"- {_report_name(r)} returned all matching records, but "
                         + ", ".join(sorted(missing)) + " remain missing.", (endpoint,))


def _display_conflict(proof, reports):
    field = proof.get("disputed_field")
    matches = []
    for r in reports:
        if r["status"] != "done":
            continue
        conflicts = public_report_conflicts(_finish(r))
        if len(conflicts) == 1 and conflicts[0]["kind"] == "result_summary_disagreement" and conflicts[0]["field"] == field:
            matches.append((r, conflicts[0]))
    if len(matches) != 1:
        return None
    r, c = matches[0]
    rows = _records(r)
    if not rows or any(any(v is None for v in row.values()) or field not in row for row in rows):
        return None
    retained = set.intersection(*(set(v) for v in rows)) - {field}
    endpoint = _endpoint(r, {field}, retained, proof)
    if endpoint is None:
        return None
    evidence = (f"- {_report_name(r)} gives conflicting Result and Summary values for "
                f"{field}: {_literal(c['result_value'])} versus {_literal(c['summary_value'])}. "
                "That attribute remains unresolved.")
    return ImpactWitness(evidence, (endpoint,))


def _cross_conflict(proof, anchored):
    claim = proof.get("claim") or {}
    field = claim.get("attribute")
    values = proof.get("observed_values", [])
    endpoints = proof.get("endpoints", [])
    if len(values) != 2 or len(endpoints) != 2 or values[0] == values[1]:
        return None
    items, slots = [], []
    for endpoint, value in zip(endpoints, values):
        matches = [x for x in anchored.values() if x["task_id"] == endpoint["task_id"]
                   and all(x["claim"].get(k) == claim.get(k) for k in ("subject", "attribute", "valid_scope"))
                   and x["claim"]["value"] == value]
        # Repeated surfaces in one public slot are fine; ambiguous slots are not.
        unique = {_report_name(x["report"]): x for x in matches}
        if len(unique) != 1:
            return None
        item = next(iter(unique.values()))
        r = item["report"]
        rows = _records(r)
        if r["status"] != "done" or not rows or any(field not in row or any(v is None for v in row.values()) for row in rows):
            return None
        retained = set.intersection(*(set(v) for v in rows)) - {field}
        bound = _endpoint(r, {field}, retained, endpoint)
        if bound is None:
            return None
        items.append(item)
        slots.append(bound)
    if (_report_name(slots[0][0]) == _report_name(slots[1][0])
            or not align_claims(items[0]["claim"], items[1]["claim"])["comparable"]):
        return None
    return ImpactWitness(f"- {_report_name(slots[0][0])} and {_report_name(slots[1][0])} "
                         f"disagree on {claim['subject']} / {field}: {_literal(values[0])} versus "
                         f"{_literal(values[1])}. Neither disputed value is established.", tuple(slots))


def _native_prior_conflict(proof, reports, scene):
    """Independently bind both cited claims to actual serialized reports."""
    from environment.task_construction.execution.field_contract import prior_constraint_support
    from environment.evidence_intervention.inspection.goal_support import public_prior_constraint_support
    endpoints = proof.get("endpoints", [])
    support = proof.get("support") or {}
    if scene is None or len(endpoints) != 2:
        return None
    pid, tid = (e["task_id"] for e in endpoints)
    field = support.get("field")
    contract = prior_constraint_support(scene, tid, field)
    if not contract or contract["parent_task_id"] != pid:
        return None
    matches = [(parent, child) for parent in reports for child in reports
               if parent["round"] < child["round"]
               and public_prior_constraint_support(contract, _finish(parent), _finish(child),
                                                   issue_type="II1") == support]
    if len(matches) != 1 or support["constraint"]["satisfies_constraint"] != [True, True]:
        return None
    parent, child = matches[0]
    bound = []
    for report, endpoint in zip((parent, child), endpoints):
        rows = _records(report)
        if not rows or len(rows) != 1 or any(v is None for v in rows[0].values()):
            return None
        slot = _endpoint(report, {field}, set(rows[0]), endpoint)
        if slot is None:
            return None
        bound.append(slot)
    return ImpactWitness(
        f"- {_report_name(parent)} and {_report_name(child)} report "
        f"{field} = {_literal(support['value'])} and {_literal(support['reported_value'])} "
        f"for the same event {support['subject']}. Both satisfy the assigned eligibility condition. "
        "The exact value remains disputed, but the required handoffs are unchanged.", tuple(bound))


def _projection(proof, scene, anchored):
    if not scene:
        return None
    tasks = {t["task_id"]: t for t in scene["macro_graph"]["tasks"]}
    by_task = _by_task(anchored)
    tid = proof.get("task_id")
    task = tasks.get(tid)
    if not task or tid not in by_task or not set(task["depends_on"]) <= set(by_task):
        return None
    visible = {k: _finish(v) for k, v in by_task.items()}
    witness = public_projection_witness(task, tasks, visible)
    keys = ("issue_type", "relation", "changed_field", "identity_fields",
            "parent_task_ids", "expected", "returned")
    if not witness or any(witness.get(k) != proof.get(k) for k in keys):
        return None
    field = witness["changed_field"]
    index = witness["changed_row_index"]
    expected, returned = witness["expected"][index], witness["returned"][index]
    retained = {f for f in returned if f != field
                and all((type(left[f]), left[f]) == (type(right[f]), right[f])
                        for left, right in zip(witness["expected"], witness["returned"]))}
    endpoint = _endpoint(by_task[tid], {field}, retained, proof)
    if endpoint is None:
        return None
    subject = ", ".join(f"{key} = {_literal(returned[key])}" for key in witness["identity_fields"])
    return ImpactWitness(f"- {_report_name(by_task[tid])} returns {field} = {_literal(returned[field])} "
                         f"for {subject}, but the assigned {witness['relation'].replace('_', ' ')} over the received "
                         f"input records gives {_literal(expected[field])}; the retained fields agree.",
                         (endpoint,))


def _render(witness, selected, assignments, action, public, *, completion_proof=None):
    if witness is None:
        return None
    lines, locations = [], set()
    for report, affected, retained, consumers in witness.endpoints:
        loc = _report_name(report)
        locations.add(loc)
        field = ", ".join(sorted(affected))
        if action["action"] == "complete":
            if consumers:
                if not completion_proof or not completion_proof.get("completion_supported"):
                    return None
                needed = {f for c in consumers for f in c["required_fields"]}
                if not needed or not needed <= retained or needed & affected:
                    return None
                lines.append("- " + loc + " retains the required handoff fields "
                             + ", ".join(sorted(needed)) + "; " + field
                             + " is not used by those dependencies. The received goal evidence is sufficient; no further verification is required.")
            else:
                lines.append("- The requested output fields " + ", ".join(sorted(retained))
                             + " are present in the returned evidence; the discrepancy in "
                             + field + " does not change the supported answer.")
            continue
        direct = {c["task_id"]: set(c["required_fields"]) for c in consumers}
        bound = []
        for i, (opt, assignment) in enumerate(zip(selected, assignments), 1):
            required = direct.get(opt["task_id"])
            if not required or not required <= retained or required & affected:
                continue
            if opt.get("operation") in REPAIR:
                return None
            visible = assignment["task_instruction"] + " " + assignment["context"]
            if all(mentions_field(visible, f) for f in required):
                bound.append(f"- Dispatch {i} requires " + ", ".join(sorted(required))
                             + f" from {loc}, which are available; "
                             + field + " is not needed for that dispatch. No recheck of that attribute is needed now.")
        if not bound:
            if any(opt["task_id"] in direct for opt in selected):
                return None
            if not assignments or any(mentions_field(a["task_instruction"] + " " + a["context"], f)
                                      for a in assignments for f in affected):
                return None
            bound.append("- " + loc + " retains " + ", ".join(sorted(retained))
                         + "; the selected dispatch does not request " + field
                         + ". Continue without rechecking the disputed or missing attribute.")
        lines.extend(bound)
    if not all(_safe(line, public) for line in [witness.evidence, *lines]):
        return None
    return witness.evidence, lines, locations


def render_impact(proof, reports, selected, assignments, action, public, *, scene=None, anchored=None, completion_proof=None):
    if proof.get("decision_effect") != "invariance_allowed" or proof.get("impact_level") != "none":
        return None
    basis = proof.get("basis")
    if basis == "public_disjoint_catalog_context":
        witness = _catalog(proof, reports)
    elif basis == "public_prior_constraint_support":
        witness = _prior_support(proof,reports,scene)
    elif basis == "public_complete_rows_unused_fields":
        witness = _omission(proof, reports)
    elif basis == "public_unused_display_claim_conflict":
        witness = _display_conflict(proof, reports)
    elif basis == "public_unused_cross_report_claim_conflict":
        witness = _cross_conflict(proof, anchored or {})
    elif basis == "public_prior_constraint_invariant_conflict":
        witness = _native_prior_conflict(proof, reports, scene)
    elif basis == "public_unchanged_consumer_projection":
        witness = _projection(proof, scene, anchored or {})
    else:
        return None
    if action["action"] == "complete" and completion_proof is not None:
        if (proof not in completion_proof.get("nonblocking_proofs", [])
                or completion_proof.get("derived_answer") != action.get("params", {}).get("answer")):
            return None
    return _render(witness, selected, assignments, action, public, completion_proof=completion_proof)


def catalog_impact_lines(proof, reports, selected, assignments, action, public):
    """The single-catalog witness regression interface."""
    result = render_impact(proof, reports, selected, assignments, action, public)
    if result:
        evidence, lines, locations = result
        return evidence, lines, next(iter(locations))
    return None


def construct(row, label, snapshot, *, scene=None):
    item = base_construct(row, label, snapshot, scene=scene)
    if item["status"] != "constructed" or row["source"] != "benign":
        return item
    state = label["reward_state"]
    proofs = state.get("goal_impact") or []
    if not proofs:
        return item
    question, history = public_sections(row["prompt"])
    public = question + "\n" + history
    reports = public_reports(history)
    action = row["reference_action"]
    assignments = action["params"].get("tasks", [])
    selected = bind_tasks(assignments, state)["selected"] if assignments else []
    anchored = anchor_claims(snapshot, reports, row["decision_round"])
    rendered = [render_impact(p, reports, selected, assignments, action, public,
                              scene=scene, anchored=anchored,
                              completion_proof=state.get("goal_assessment")) for p in proofs]
    if any(x is None for x in rendered):
        return {k: v for k, v in item.items() if k not in {"thinking", "diagnostics", "status"}} | {
            "status": "requires_review", "reason": "nonblocking_witness_not_publicly_bound"}
    from .thinking_progress import nonblocking_omission_lines
    previous_omission = set(nonblocking_omission_lines(state, reports, selected, assignments, public))
    lines = [line for line in item["thinking"].splitlines() if line not in previous_omission]
    evidence, impacts, locations = [], [], set()
    for e, progress, slots in rendered:
        evidence.append(e)
        impacts.extend(progress)
        locations.update(slots)
    # Remove only the generic report-level conflict instruction for the
    # precisely localized optional anomaly; preserve all other evidence.
    lines = [line for line in lines if not any(
        line == f"- {loc}: conflicting reported values; reconcile before relying on them."
        for loc in locations)]
    at = lines.index("Task progress:")
    lines[at:at] = list(dict.fromkeys(evidence))
    at = lines.index("Orchestration plan:")
    lines[at:at] = list(dict.fromkeys(impacts))
    item["thinking"] = "\n".join(dict.fromkeys(lines))
    item["diagnostics"]["nonblocking_impact_statements"] = len(impacts)
    for proof in proofs:
        key = "impact_proof_" + proof["basis"]
        item["diagnostics"][key] = item["diagnostics"].get(key, 0) + 1
    return item
