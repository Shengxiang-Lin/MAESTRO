"""Public task requirements, readiness and conditional dependency impact."""
from __future__ import annotations

from collections import defaultdict
import re

from environment.identifiers import PUBLIC_IDENTIFIER
from environment.evidence_intervention.orchestration.action_binding import _mentions, mentions_field

from .thinking_context import REPAIR, _by_task, _report_key, _report_name, _safe

def output_goal_lines(question, scene, selected, completing, public):
    """Expose only output requirements literally supported by the question."""
    goal = question.split("==== INITIAL TASK INPUTS", 1)[0].split(
        "==== AVAILABLE EVIDENCE SOURCES", 1)[0].strip()
    names = []
    if scene:
        bindings = (scene.get("problem_spec", {}).get("macro_plan", {})
                    .get("goal_spec", {}).get("output_spec", {}).get("bindings", {}))
        if isinstance(bindings, dict):
            names = [field for field in bindings.values()
                     if isinstance(field, str) and field != "answer" and _mentions(goal, field)]
    names = list(dict.fromkeys(names + re.findall(r"\b[a-z][a-z0-9]+(?:_[a-z0-9]+)+\b", goal)))
    for pattern in (r"\bmidpoint date\b", r"\belapsed days\b",
                    r"\bcount of distinct logged observations\b",
                    r"\bwhich (?:observed )?count is higher\b",
                    r"\bgreat-circle distance\b"):
        match = re.search(pattern, goal, re.I)
        if match and not _mentions(" ".join(names), match[0].replace(" ", "_")):
            names.append(match[0])
    constraints = []
    for pattern in (r"\b(?:only )?completed (?:research experiment review|review events?|reviews?)\b",
                    r"\bdated in or after \d{4}\b", r"\bYYYY-MM-DD\b"):
        match = re.search(pattern, goal, re.I)
        if match:
            constraints.append(match[0])
    lines = []
    if names:
        lines.append("- Final requested outputs: " + ", ".join(names[:8]) + ".")
    if constraints:
        lines.append("- Explicit constraints: " + "; ".join(constraints) + ".")
    return [line for line in lines if _safe(line, public)]


def progress_lines(question, reports, anchored, selected, tasks, relations, public):
    """Summarize delivery, readiness, unresolved work and conditional progress.

    Do not equate 'done' with truth or serialize a hidden future DAG. Name
    only current bound obligations or actual returned report locations.
    """
    result, next_steps = [], []
    report_lookup = _by_task(anchored)
    disputed = {cid for _, pair in relations["conflict"] for cid in pair}
    disputed_slots = {_report_key(anchored[cid]["report"]) for cid in disputed}
    fields_by_slot = defaultdict(set)
    for item in anchored.values():
        fields_by_slot[_report_key(item["report"])].add(item["claim"]["attribute"])
    # The exact user goal precedes the initial observation/source catalog.
    goal = question.split("==== INITIAL TASK INPUTS", 1)[0].split(
        "==== AVAILABLE EVIDENCE SOURCES", 1)[0].strip()
    requirements = ["- " + " ".join(goal.split())] if goal and len(goal) <= 1600 and _safe(goal, public) else []
    if not reports:
        result.append("- Initial planning: no returned subtasks; start with the current independent evidence goals.")
    else:
        relevant = {p for o in selected for p in o.get("required_parent_fields", {})}
        relevant |= {o["task_id"] for o in selected}
        # Include current parents first, then recent returns; no implication
        # that unmentioned or unparsed reports are missing.
        prioritized = sorted(reports, key=lambda r: (
            0 if any(_report_key(report_lookup[t]) == _report_key(r)
                     for t in relevant if t in report_lookup) else 1,
            -r["round"], r["slot"]))
        for report in prioritized[:6]:
            loc = _report_name(report)
            if _report_key(report) in disputed_slots:
                result.append(f"- {loc}: conflicting reported values; reconcile before relying on them.")
            elif report["status"] == "done" and report["result"] not in {"", "-", "(no result)"}:
                names = sorted(fields_by_slot[_report_key(report)])[:6]
                fields = "; reported fields: " + ", ".join(names) if names else ""
                line = f"- {loc}: returned evidence available for assessment{fields}."
                if _safe(line, public):
                    result.append(line)
            elif report["status"] == "partial":
                result.append(f"- {loc}: reported partial delivery; assess the remaining required evidence.")
            else:
                result.append(f"- {loc}: reported status {report['status']}; do not presume a complete handoff.")
    for i, (option, assignment) in enumerate(zip(selected, tasks), 1):
        for parent, fields in sorted(option.get("required_parent_fields", {}).items()):
            report = report_lookup.get(parent)
            explicit = [field for field in fields if (
                _mentions(assignment["task_instruction"], field)
                or _mentions(assignment["context"], field))]
            if report and explicit and _report_key(report) not in disputed_slots:
                line = (f"- Dispatch {i} requires " + ", ".join(explicit)
                        + f" from earlier {_report_name(report)}; assess the returned values in scope.")
                if _safe(line, public):
                    result.append(line)
    if selected:
        def goals(repair):
            return [f"dispatch {i} (" + ", ".join(opt["target_fields"]) + ")"
                    for i, opt in enumerate(selected, 1)
                    if (opt["operation"] in REPAIR) == repair]
        repairs, advance = goals(True), goals(False)
        if advance:
            next_steps.append("- Ready for current dispatch: " + "; ".join(advance) + ".")
        if repairs:
            next_steps.append("- Ready for verification or repair: " + "; ".join(repairs) + ".")
            next_steps.append("- Defer dependent work that needs the unresolved findings until usable evidence returns.")
        next_steps.append("- Remaining goal: after this batch, check the original requested outputs and constraints; continue only with still-needed retrieval, matching or derivation.")
    else:
        next_steps.append("- Completion: assess the original requested outputs together with the returned evidence; no further dispatch is selected.")
    return requirements, result[:10] + next_steps


def dependency_impact_lines(selected, reports, anchored, state, public):
    """Explain conditional impact on already visible evidence, not hidden future tasks."""
    by_task = _by_task(anchored)
    result = []
    for i, opt in enumerate(selected, 1):
        if opt["operation"] not in REPAIR:
            continue
        parent = by_task.get(opt["task_id"])
        if parent is None:
            continue
        fields = [field for field in opt["target_fields"]
                  if mentions_field(parent["task"] + "\n" + parent["result"], field)]
        if not fields:
            continue
        # Dependency metadata validates scope; the later public assignment
        # must independently name the repaired field or its returned key.
        keys = [item["claim"]["value"] for item in anchored.values()
                if item["task_id"] == opt["task_id"]
                and item["claim"]["attribute"] in fields
                and isinstance(item["claim"]["value"], str)
                and PUBLIC_IDENTIFIER.fullmatch(item["claim"]["value"])]
        for tid in opt.get("descendants", []):
            child = by_task.get(tid)
            if child is None or child["round"] <= parent["round"]:
                continue
            if not (any(mentions_field(child["task"], field) for field in fields)
                    or any(_mentions(child["task"], key) for key in keys)):
                continue
            line = (f"- Dispatch {i} rechecks " + ", ".join(fields)
                    + f" from {_report_name(parent)}; {_report_name(child)} "
                    "requested a related field or key. Treat that downstream finding as provisional "
                    "until the recheck establishes whether its input needs updating.")
            if _safe(line, public) and line not in result:
                result.append(line)
    # Explain independent forward progress in terms of the actual current
    # batch, without enumerating the unobserved remainder of the task graph.
    repairs = [opt for opt in selected if opt["operation"] in REPAIR]
    if repairs:
        for i, opt in enumerate(selected, 1):
            if opt["operation"] in REPAIR:
                continue
            if any(opt["task_id"] in repair.get("descendants", []) for repair in repairs):
                continue
            fields = ", ".join(opt["target_fields"])
            line = f"- Dispatch {i} can advance {fields} without waiting for the selected repair results."
            if _safe(line, public):
                result.append(line)
    return result[:4]


def nonblocking_omission_lines(state, reports, selected, tasks, public):
    """Render only a replay-verified omission independently anchored in history.

    A private impact proof validates the relationship; it cannot invent a
    report or a field. Explain a selected consumer, not a hidden future DAG.
    """
    from environment.evidence_intervention.reporting.surface import (
        COMPLETE_ROW_PARTIAL_FIELDS, delivered_records,
    )
    lines = []
    for proof in state.get("goal_impact", []):
        if (proof.get("basis") != "public_complete_rows_unused_fields"
                or proof.get("decision_effect") != "invariance_allowed"):
            continue
        missing = set(proof.get("missing_fields", []))
        available = set(proof.get("available_fields", []))
        if not missing or not available or missing & available:
            continue
        matches = []
        for report in reports:
            if (report["status"] not in {"done", "partial"}
                    or COMPLETE_ROW_PARTIAL_FIELDS not in report["summary"]):
                continue
            rows = delivered_records(report["result"])
            if rows and all(set(r["values"]) == missing | available
                            and all(r["values"][f] is None for f in missing)
                            and all(r["values"][f] is not None for f in available)
                            for r in rows):
                matches.append(report)
        if len(matches) != 1:
            continue
        consumers = {c["task_id"]: set(c["required_fields"])
                     for c in proof.get("direct_consumers", [])}
        for index, (opt, assignment) in enumerate(zip(selected, tasks), 1):
            fields = consumers.get(opt["task_id"])
            if (opt["operation"] in REPAIR or not fields or not fields <= available
                    or not all(mentions_field(assignment["task_instruction"] + " " +
                                              assignment["context"], f) for f in fields)):
                continue
            line = (f"- {_report_name(matches[0])} returned all matching records; "
                    + ", ".join(sorted(missing)) + " remain missing. Dispatch "
                    + str(index) + " needs " + ", ".join(sorted(fields))
                    + ", which are available; this omission does not block that dispatch.")
            if _safe(line, public) and line not in lines:
                lines.append(line)
    return lines
