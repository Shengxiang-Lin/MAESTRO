"""Intervention-only goal impact projection, grounded again in the visible prompt."""
from __future__ import annotations

from .thinking import construct as base_construct
from .thinking_context import public_sections, public_reports, _report_name, _safe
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


def catalog_impact_lines(proof, reports, selected, assignments, action, public):
    """Explain the actual consumer when bound; do not reveal unseen DAG nodes."""
    if (proof.get("basis") != "public_disjoint_catalog_context"
            or proof.get("decision_effect") != "invariance_allowed"
            or proof.get("impact_level") != "none"):
        return None
    issue = proof.get("contextual_issue") or {}
    witness = _visible_catalog_witness(reports, issue)
    if witness is None:
        return None
    report, found = witness
    fields = set(proof.get("handoff_fields", []))
    affected = set(found.get("affected_fields", [found["field"]])) | {found["field"]}
    if not fields or fields & affected:
        return None
    rows = public_rows({"finish_result": {"status": report["status"],
                        "result": report["result"]}}, sorted(fields))
    if not rows or any(set(r) != fields or any(v is None for v in r.values()) for r in rows):
        return None
    from .thinking_context import _literal
    evidence = (f"- {_report_name(report)}: {found['subject']} / {found['field']} "
                f"is reported as {_literal(found['reported_value'])}; the visible "
                f"relation indicates {_literal(found['relation_implied_value'])}. "
                "Do not assume the disputed attribute is resolved.")
    consumers = {c["task_id"]: set(c["required_fields"])
                 for c in proof.get("direct_consumers", [])}
    lines = []
    if action["action"] == "complete":
        lines.append("- The requested output fields " + ", ".join(sorted(fields))
                     + " are present in the returned evidence; the discrepancy in "
                     + found["field"] + " does not change the supported answer.")
    else:
        for i, (opt, assignment) in enumerate(zip(selected, assignments), 1):
            required = consumers.get(opt["task_id"])
            if not required or not required <= fields or required & affected:
                continue
            visible = assignment["task_instruction"] + " " + assignment["context"]
            if not all(mentions_field(visible, f) for f in required):
                continue
            lines.append(f"- Dispatch {i} requires " + ", ".join(sorted(required))
                         + f" from {_report_name(report)}, which are available; "
                         + found["field"] + " is not needed for that dispatch. No recheck of that attribute is needed now.")
        if not lines:
            # A later dispatch may not consume this report directly. The
            # verified handoff is unchanged, but do not invent its future consumer.
            if not assignments or any(mentions_field(a["task_instruction"] + " " + a["context"], field)
                    for a in assignments for field in affected):
                return None
            lines.append("- The returned handoff contains " + ", ".join(sorted(fields))
                         + "; the discrepancy is outside these fields. The selected "
                           "dispatch does not request that disputed attribute, so continue without rechecking it.")
    if not all(_safe(line, public) for line in [evidence, *lines]):
        return None
    return evidence, lines, _report_name(report)


def construct(row, label, snapshot, *, scene=None):
    item = base_construct(row, label, snapshot, scene=scene)
    if item["status"] != "constructed" or row["source"] != "benign":
        return item
    state = label["reward_state"]
    proofs = state.get("goal_impact") or []
    catalog = [p for p in proofs if p.get("basis") == "public_disjoint_catalog_context"]
    if not catalog:
        return item
    question, history = public_sections(row["prompt"])
    public = question + "\n" + history
    reports = public_reports(history)
    action = row["reference_action"]
    assignments = action["params"].get("tasks", [])
    selected = bind_tasks(assignments, state)["selected"] if assignments else []
    rendered = [catalog_impact_lines(p, reports, selected, assignments, action, public)
                for p in catalog]
    if any(x is None for x in rendered):
        return {k: v for k, v in item.items() if k not in {"thinking", "diagnostics", "status"}} | {
            "status": "requires_review", "reason": "nonblocking_catalog_witness_not_publicly_bound"}
    lines = item["thinking"].splitlines()
    evidence, impacts, locations = [], [], set()
    for e, progress, loc in rendered:
        evidence.append(e)
        impacts.extend(progress)
        locations.add(loc)
    # Remove only the generic report-level conflict instruction for the
    # precisely localized optional anomaly; preserve all other evidence.
    lines = [line for line in lines if not any(
        line == f"- {loc}: conflicting reported values; reconcile before relying on them."
        for loc in locations)]
    at = lines.index("Task progress:")
    lines[at:at] = list(dict.fromkeys(evidence))
    at = lines.index("Orchestration plan:")
    lines[at:at] = list(dict.fromkeys(impacts))
    item["thinking"] = "\n".join(lines)
    item["diagnostics"]["nonblocking_catalog_statements"] = len(impacts)
    return item
