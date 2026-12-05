"""Semantic evaluation reference for a single pre-action state.

Only existing public repair goals, delivered reports and their active
relationships determine historical issues. Reference contracts are hints,
not a required action sequence. No World observations or operator IR are sent.
"""
from __future__ import annotations

from collections import defaultdict
import json
import re

from environment.evidence_intervention.reporting.work_evidence import (
    public_filter_values, visible_filter_discrepancy, visible_work_discrepancy,
)
from environment.evidence_intervention.inspection.claim_comparison import public_report_conflicts
from environment.evidence_intervention.inspection.joint_evidence import joint_witness
from environment.evidence_intervention.inspection.public_records import public_rows
from environment.evidence_intervention.inspection.joint_constraints import candidate_sets, violation


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _unique(items):
    return list(dict.fromkeys(items))


def _task_map(scene):
    return {task["task_id"]: task for task in scene["macro_graph"]["tasks"]}


def _fields(task):
    return task.get("outputs", {}).get("typed_relation", [])


def _descendants(tid, tasks):
    found, pending = set(), [tid]
    while pending:
        parent = pending.pop()
        for child, task in tasks.items():
            if child not in found and child != tid and parent in task.get("depends_on", []):
                found.add(child)
                pending.append(child)
    return [k for k in tasks if k in found]


def _semantic_goal(task, tasks, *, unique_dossier=False):
    """Describe relational obligations by their products, not executable IDs.

    Collapse a same-key inner-join chain into one matching obligation only
    when the intermediate product has not been filtered, projected or used
    elsewhere. Aggregation produces a new named relation before later joins.
    The user's distinct-observation condition is not inferred from row count.
    """
    scopes = {}
    for parent in task.get("depends_on", []):
        p = tasks.get(parent, {})
        nodes = p.get("operator_chain", [])
        terminal = p.get("program_node_id") or (nodes[-1].get("id") if nodes else None)
        if terminal:
            scopes[terminal] = parent
    for i, node in enumerate(task.get("external_inputs", [])):
        fields = task.get("input_schema", {}).get(f"input_{i}", [])
        scopes.setdefault(node, "earlier " + (", ".join(fields) or "evidence"))
    chain = task.get("operator_chain", [])
    uses = defaultdict(int)
    for node in chain:
        for parent in node.get("inputs", []):
            uses[parent] += 1
    # Each scope has a distinct display name. A join product is represented
    # by its original participants; aggregate scope never aliases raw rows.
    clauses, join_groups = [], {}
    for node in chain:
        op = node.get("op", "operation")
        ids = node.get("inputs", [])
        inputs = [scopes.get(n, "earlier evidence") for n in ids]
        scope = inputs[0] if inputs else "available evidence"
        sid = node.get("source_id")
        if op == "scan":
            scope = sid or scope
        elif op == "lookup_by_key":
            key, foreign = node.get("source_key_field"), node.get("input_key_field")
            clauses.append(f"Retrieve from {sid} by {key} using {scope}.{foreign}")
            scope = sid or scope
        elif op in ("filter_eq", "filter_gte"):
            comparator = "=" if op == "filter_eq" else ">="
            clauses.append(f"{scope}: {node.get('field')} {comparator} {_json(node.get('value'))}")
        elif op == "join":
            left = inputs[0] if inputs else "left evidence"
            right = inputs[1] if len(inputs) > 1 else "right evidence"
            lk, rk = node.get("left_on"), node.get("right_on")
            prior = join_groups.get(ids[0]) if len(ids) == 2 else None
            if prior and prior[0] == lk == rk and uses[ids[0]] == 1:
                key, members, index = prior
                members = members + [right]
                clauses[index] = f"Match {', '.join(members)} on {key}"
            else:
                members = [left, right]
                index = len(clauses)
                clauses.append(f"Match {left} and {right} on {lk}" if lk == rk
                               else f"Match {left}.{lk} with {right}.{rk}")
            scope = "match(" + ", ".join(members) + ")"
            if lk == rk and node.get("id"):
                join_groups[node["id"]] = (lk, members, index)
        elif op == "project":
            # Projection before distinct/count affects the identity of rows.
            # Keep nonterminal projections used for a downstream reduction.
            if node.get("rename_fields"):
                clauses.append(f"{scope}: rename " + ", ".join(
                    f"{k} to {v}" for k, v in node["rename_fields"].items()))
            fields = node.get("fields", [])
            if fields and any(x.get("op") in {"unique", "count", "group_count"}
                              and node.get("id") in x.get("inputs", []) for x in chain):
                clauses.append(f"Retain {', '.join(fields)} from {scope}")
        elif op == "unique":
            clauses.append(f"Deduplicate {scope}")
            if unique_dossier:
                # Uniqueness belongs to the final cross-pair intersection,
                # not each individual clue-pair candidate set.
                if any(x.get("op") == "lookup_by_key" and x.get("source_id") == "entity_index"
                       and node.get("id") in x.get("inputs", []) for x in chain):
                    clauses.append("Require exactly one common dossier across all three clue-pair sets")
        elif op == "group_count":
            clauses.append(f"Count selected rows in {scope} per {node.get('field')} before subsequent joins")
            scope = f"counts({scope})"
        elif op == "count":
            clauses.append(f"Count selected rows in {scope}")
            scope = f"count({scope})"
        elif op == "goal_compute":
            goal = node.get("goal_operation") or {}
            args = ", ".join(node.get("input_fields", []))
            modifiers = {k: v for k, v in goal.items() if k not in {"id", "inputs", "op", "output", "type"}}
            clauses.append(f"{node.get('output_field')} = {goal.get('op')}({args})"
                           + (" " + _json(modifiers) if modifiers else ""))
        elif op == "goal_format":
            clauses.append("Return " + str(node.get("output_kind", "answer")) + " with "
                           + ", ".join(k if k == v else f"{k} from {v}"
                                       for k, v in node.get("bindings", {}).items()))
            if node.get("field_types"):
                clauses.append("Answer types: " + _json(node["field_types"]))
        else:
            args = {k: v for k, v in node.items()
                    if k not in {"id", "op", "inputs", "evidence_acquisition"}}
            clauses.append(f"{op} on {', '.join(inputs) or scope}: {_json(args)}")
        acquisition = node.get("evidence_acquisition") or {}
        strategy = acquisition.get("strategy")
        steps = [x.get("tool") for x in acquisition.get("tool_steps", []) if x.get("tool")]
        if not steps and acquisition.get("tool"):
            steps = [acquisition["tool"]]
        if strategy or steps:
            clauses.append(f"{sid}: " + (str(strategy) + " " if strategy else "")
                           + (" then ".join(steps) if steps else ""))
        if node.get("id"):
            scopes[node["id"]] = scope
    # Scan-only macros still have an explicit semantic obligation.
    return "; ".join(clauses) or ("Retrieve " + ", ".join(_fields(task))
                                  + " from " + ", ".join(task.get("source_ids", [])))


def _report_blocks(prompt):
    """Extract only recognized O1 history. Unknown layout gives no witness.

    Keep task/result/summary/trace text exact; never reconstruct a missing
    delivery from an oracle. The original prompt is still supplied to Judge.
    """
    if prompt.count("==== SUBTASK HISTORY ====") != 1 or prompt.count("==== AVAILABLE TOOLS (for SubAgents) ====") != 1:
        return []
    history = prompt.split("==== SUBTASK HISTORY ====", 1)[1].split("==== AVAILABLE TOOLS (for SubAgents) ====", 1)[0]
    blocks = []
    attempts = list(re.finditer(r"(?m)^\[Attempt (\d+)\]([^\n]*)\n", history))
    for i, attempt in enumerate(attempts):
        chunk = history[attempt.end():attempts[i + 1].start() if i + 1 < len(attempts) else len(history)]
        chunk = re.sub(r"\n---\nSummary: \d+/\d+ subtasks done\s*$", "", chunk)
        batch = re.split(r"(?m)^  \[\d+\] ([^\n]*)\n", chunk)
        pairs = list(zip(batch[1::2], batch[2::2]))
        if not pairs and " | Model: " in attempt[2]:
            pairs = [(attempt[2], chunk)]
        for slot, (header, report) in enumerate(pairs, 1):
            match = re.search(r"(?m)^[ \t]*[├└]─ Task: ", report)
            if match is None:
                continue
            parts = re.split(r"(?m)^[ \t]*[├└]─ (Result|Summary|Trace summary):[ \t]*", report[match.end():])
            keys = parts[1::2]
            if len(keys) != len(set(keys)):
                continue
            status_match = re.search(r"\b(done|partial|missing|failed|error)\s*\|", header)
            if not status_match:
                continue
            fields = {k: v.strip() for k, v in zip(keys, parts[2::2])}
            blocks.append({"instruction": parts[0].strip(), "round": int(attempt[1]),
                           "status": status_match[1], "slot": slot, **fields})
    return blocks


def _literal(text, value):
    return re.search(r"(?<![\w-])" + re.escape(str(value).casefold()) + r"(?![\w-])", text.casefold()) is not None


def _latest_report(task, reports, tasks):
    sources = task.get("source_ids", [])
    if not sources:
        return None
    # Map only unambiguous source scopes; exact raw history remains the
    # fallback for source-free, combined or unfamiliar report formats.
    peers = [t for t in tasks.values() if t.get("source_ids") and set(t["source_ids"]) == set(sources)]
    if len(peers) != 1:
        return None
    all_sources = {sid for t in tasks.values() for sid in t.get("source_ids", [])}
    candidates = [r for r in reports
                  if {sid for sid in all_sources if _literal(r["instruction"], sid)} == set(sources)]
    if not candidates:
        return None
    newest = max(r["round"] for r in candidates)
    latest = [r for r in candidates if r["round"] == newest]
    return latest[0] if len(latest) == 1 else None


def _public_report(report):
    result = report.get("Result", "")
    if result.startswith('"') and result.endswith('"'):
        result = result[1:-1]
    return {"task_instruction": report["instruction"],
            "trace_summary": report.get("Trace summary", ""),
            "finish_result": {"status": report["status"], "result": result,
                              "summary": report.get("Summary", "")}}


def _public_findings(task, report):
    """Return typed, individually grounded findings; never guess fault origin."""
    if report is None:
        return []
    public = _public_report(report)
    text = " ".join(report.get(k, "") for k in ("Summary", "Trace summary"))
    findings = []
    if report["status"] in {"missing", "partial", "failed", "error"}:
        findings.append({"type": "missing_evidence",
                         "witness": f"Delivered report status: {report['status']}."})
    for conflict in public_report_conflicts(public):
        findings.append({
            "type": "intra_report_inconsistency",
            "subject": conflict["subject"], "attribute": conflict["field"],
            "witness": f"{conflict['kind']}: {conflict['result_value']} versus {conflict['summary_value']}.",
            "observed_values": [conflict["result_value"], conflict["summary_value"]],
        })
    if _fields(task) == ["case_id"]:
        rows = public_rows(public, ["case_id"])
        if rows and all(isinstance(row.get("case_id"), str) for row in rows):
            issue = visible_filter_discrepancy(text, {row["case_id"] for row in rows})
            if issue:
                findings.append({"type": "joint_incompatibility", "witness": issue})
    issue = visible_work_discrepancy(text)
    if issue:
        kind = ("intra_report_inconsistency" if "independent verification" in issue
                else "dependency_inconsistency" if "identifiers disagree" in issue
                else "joint_incompatibility")
        findings.append({"type": kind, "witness": issue})
    # Bind each constraint to the originating source, without assigning an
    # unscoped reported value to one source. A value outside every candidate
    # predicate is a visible discrepancy; satisfying one is inconclusive.
    scopes, filters = {}, defaultdict(list)
    instruction = report["instruction"].casefold().replace("_", " ")
    for node in task.get("operator_chain", []):
        inputs = node.get("inputs", [])
        scope = node.get("source_id") or (scopes.get(inputs[0]) if len(inputs) == 1 else None)
        if node.get("id"):
            scopes[node["id"]] = scope
        field, limit = node.get("field"), node.get("value")
        if (node.get("op") in {"filter_eq", "filter_gte"} and isinstance(field, str)
                and type(limit) in {str, int, float}
                and field.casefold().replace("_", " ") in instruction
                and _literal(instruction, limit)):
            if node["op"] == "filter_gte" and not any(x in instruction for x in (
                "at least", ">=", "minimum", "no less than", "greater than or equal", "or more"
            )):
                continue
            if node["op"] == "filter_eq" and not any(x in instruction for x in ("equal", "=", "matching", "matches")):
                continue
            filters[field].append((scope, node["op"], limit))
    for field, conditions in filters.items():
        for value in public_filter_values(text, field):
            def satisfies(op, bound):
                return value == bound if op == "filter_eq" else (
                    type(value) in (int, float) and type(bound) in (int, float) and value >= bound)
            if not any(satisfies(op, bound) for _, op, bound in conditions):
                required = [{"source": source, "field": field,
                             "comparison": "=" if op == "filter_eq" else ">=", "value": bound}
                            for source, op, bound in conditions]
                findings.append({"type": "constraint_violation", "attribute": field,
                                 "required_constraints": required,
                                 "observed_value": value,
                                 "witness": f"Report states retained {field} = {_json(value)}, inconsistent with every listed source-specific predicate. Source attribution is unresolved."})
    return findings


def _claim_view(claim):
    return {k: claim[k] for k in ("report_task_id", "observed_in_round", "source_id",
            "provenance_source_ids", "fact_refs", "surface", "value", "revision_seq")
            if k in claim and claim[k] not in (None, [], "")}


def historical_assessment(scene, state, snapshot, visible_prompt, *, audit=None):
    audit = audit if audit is not None else defaultdict(int)
    tasks = _task_map(scene)
    goals = {g["task_id"]: g for g in state.get("actionable", [])}
    repairs = {tid: g for tid, g in goals.items() if g.get("kind") == "repair"}
    blocked = set(state.get("blocked_task_ids", [])) | set(state.get("public_conflict_blocked_task_ids", []))
    completed = set(state.get("completed_task_ids", [])) - set(repairs) - blocked
    nodes = snapshot.get("claim_nodes", [])
    by_id = {c.get("claim_id"): c for c in nodes}
    reports = _report_blocks(visible_prompt)
    issues = []
    unresolved = []
    mapped = {}
    for tid, task in tasks.items():
        report = _latest_report(task, reports, tasks)
        observed = [c.get("observed_in_round", 0) for c in nodes if c.get("report_task_id") == tid]
        if report and observed and report["round"] < max(observed):
            report = None
        if report:
            mapped[tid] = report
    # Snapshot events and the renderer preserve delivery order in the latest
    # batch. Require exact round, contiguous slots, equal cardinality,
    # distinct tasks, compatible status and explicit source scope wherever
    # a source ID occurs. This also covers source-free synthesis reports.
    latest_round = snapshot.get("main_can_act_from_round", 1) - 1
    events = snapshot.get("report_events", [])
    batch = [x for x in reports if x["round"] == latest_round]
    event_tasks = [e.get("macro_task_id") for e in events]
    all_sources = {sid for t in tasks.values() for sid in t.get("source_ids", [])}
    def compatible(event, report):
        tid = event.get("macro_task_id")
        if tid not in tasks or event.get("status") != report["status"]:
            return False
        mentioned = {sid for sid in all_sources if _literal(report["instruction"], sid)}
        # Source-free tasks may mention their parents' sources in prose;
        # do not override a conflicting positive source match.
        expected = set(tasks[tid].get("source_ids", []))
        return not expected or not mentioned or expected <= mentioned
    if (events and len(events) == len(batch) and len(set(event_tasks)) == len(events)
            and [x["slot"] for x in batch] == list(range(1, len(batch) + 1))
            and all(compatible(e, b) for e, b in zip(events, batch))
            and all(mapped.get(tid, b)["round"] != latest_round
                    or mapped.get(tid, b)["slot"] == b["slot"]
                    for tid, b in zip(event_tasks, batch))):
        mapped.update(zip(event_tasks, batch))
        audit["aligned_latest_batch_reports"] += len(batch)
    else:
        for tid in event_tasks:
            if tid in mapped and mapped[tid]["round"] < latest_round:
                mapped.pop(tid)
    def add(issue):
        # Exact duplicates only; never merge different subjects/values/scopes.
        if issue not in issues:
            issues.append(issue)
        else:
            audit["merged_duplicate_issues"] += 1
    # Use actual delivered claims even when repair is currently blocked.
    families = {"disputed": "cross_report_contradiction",
                "intra_report_conflict": "intra_report_inconsistency",
                "partial": "missing_evidence", "missing": "missing_evidence",
                "stale": "dependency_inconsistency"}
    for claim_state in snapshot.get("claim_states", {}).values():
        status = claim_state.get("status")
        if status not in families:
            continue
        claims = [by_id[cid] for cid in claim_state.get("supporting_claim_ids", []) if cid in by_id]
        if not claims:
            claims = [c for c in nodes if c.get("subject") == claim_state.get("subject")
                      and c.get("attribute") == claim_state.get("attribute")
                      and c.get("valid_scope") == claim_state.get("valid_scope")]
        affected = _unique(c.get("report_task_id") for c in claims if c.get("report_task_id"))
        values = {_json(c.get("value")) for c in claims}
        kind = families[status]
        if not claims or (status in {"disputed", "intra_report_conflict"} and (
                len(values) < 2 or (status == "disputed" and len(affected) < 2))):
            # A state label without its two active witnesses is a concern,
            # not a proven contradiction. Keep it separate from typed issues.
            unresolved.append({"tasks": affected, "reference_status": status,
                               "subject": claim_state.get("subject"),
                               "attribute": claim_state.get("attribute"),
                               "reports": [_claim_view(c) for c in claims],
                               "affected_goals": _unique(d for t in affected for d in _descendants(t, tasks))})
            continue
        add({
            "type": kind, "subject": claim_state.get("subject"),
            "attribute": claim_state.get("attribute"), "scope": claim_state.get("valid_scope"),
            "reports": [_claim_view(c) for c in claims],
            "affected_tasks": affected,
            "affected_goals": _unique(d for t in affected for d in _descendants(t, tasks)),
            "missing_evidence": claim_state.get("missing_evidence", []),
        })
    for tid, report in mapped.items():
        # A repair or blocked prior task is a signal to examine the current
        # report; unaffected completed work is not reclassified by heuristics.
        if tid not in repairs and tid not in blocked:
            continue
        for finding in _public_findings(tasks[tid], report):
            matching = []
            if finding["type"] == "intra_report_inconsistency" and "observed_values" in finding:
                matching = [x for x in issues if x["type"] == finding["type"]
                            and x.get("affected_tasks") == [tid]
                            and x.get("subject") == finding.get("subject")
                            and x.get("attribute") == finding.get("attribute")
                            and {str(c["value"]) for c in x.get("reports", []) if "value" in c}
                                == set(finding["observed_values"])]
            if len(matching) == 1:
                witnesses = matching[0].setdefault("visible_witnesses", [])
                if finding["witness"] not in witnesses:
                    witnesses.append(finding["witness"])
                audit["merged_duplicate_issues"] += 1
                continue
            issue = {k: v for k, v in finding.items() if k != "witness"}
            issue.update(affected_tasks=[tid], affected_outputs=_fields(tasks[tid]),
                         affected_goals=_descendants(tid, tasks),
                         report_round=report["round"], visible_witnesses=[finding["witness"]])
            add(issue)
    # Reuse the environment's public-only joint checks when report mapping is
    # unambiguous. A failed uniqueness condition implicates the whole group,
    # not a selected repair target.
    public_reports = {tid: _public_report(report) for tid, report in mapped.items()}
    sets = candidate_sets(scene, tasks, public_reports)
    if sets and violation(sets) and (set(sets) & (set(repairs) | blocked)):
        intersection = sorted(set.intersection(*sets.values()))
        add({"type": "joint_incompatibility", "attribute": "case_id",
             "affected_tasks": list(sets),
             "affected_goals": _unique(d for tid in sets for d in _descendants(tid, tasks)),
             "visible_witnesses": ["The three complete reported candidate sets have "
                                   + str(len(intersection)) + " common dossiers; user requires exactly one."],
             "common_dossiers": intersection})
    # Unmapped/source-free reports remain in the full visible history; do
    # not guess their task identities merely to increase witness coverage.
    for tid in mapped:
        if tid not in repairs and tid not in blocked:
            continue
        task = tasks[tid]
        if not task.get("depends_on") or not all(p in mapped for p in task["depends_on"]):
            continue
        proof = joint_witness(task, tasks, public_reports)
        if proof and proof.get("evidence"):
            add({"type": "joint_incompatibility", "affected_tasks": [tid],
                 "affected_goals": _descendants(tid, tasks),
                 "visible_witnesses": [proof["evidence"]]})
    # A generic repair hint is redundant once a concrete issue covers that
    # task and output. Otherwise preserve uncertainty, without naming an
    # action or inventing a fault family.
    covered = {tid for issue in issues for tid in issue.get("affected_tasks", [])}
    for tid, goal in repairs.items():
        if tid in covered:
            audit["suppressed_generic_repair_hints"] += 1
        elif not any(tid in x["tasks"] for x in unresolved):
            unresolved.append({"tasks": [tid], "affected_outputs": goal.get("target_fields", _fields(tasks[tid])),
                               "affected_goals": _descendants(tid, tasks),
                               "reference_status": "requires_evidence_review"})
    # Shared origins across distinct reports are useful to the Judge without
    # serializing the entire claim graph. Only overlapping origin groups
    # for comparable claims are represented. Superseded claims aren't active.
    shared = defaultdict(list)
    for c in nodes:
        origins = set(c.get("evidence_origin_ids") or [])
        if c.get("evidence_origin_id"):
            origins.add(c["evidence_origin_id"])
        for origin in origins:
            key = (str(c.get("subject")), str(c.get("attribute")), str(c.get("valid_scope")), origin)
            shared[key].append(c)
    provenance = []
    for (subject, attribute, scope, _), claims in shared.items():
        tids = _unique(c.get("report_task_id") for c in claims if c.get("report_task_id"))
        if len(tids) > 1:
            item = {"subject": subject, "attribute": attribute, "scope": scope, "reports": tids,
                    "relation": "shared_evidence_origin_not_independent"}
            if item not in provenance:
                provenance.append(item)
    # Explicit revisions are relevant when downstream evidence may still
    # rely on older versions. Do not claim the new value is true.
    revisions = _unique(c["report_task_id"] for c in nodes
                        if c.get("revision_of") and c.get("report_task_id"))
    revisions = _unique(revisions + [e["macro_task_id"] for e in snapshot.get("report_events", [])
                                    if e.get("replaced_earlier_report") and e.get("macro_task_id")])
    return {
        "completed_work": [
            {"task": tid, "outputs": _fields(task), "sources": task.get("source_ids", [])}
            for tid, task in tasks.items() if tid in completed
        ],
        "observable_issues": issues,
        "unlocalized_concerns": unresolved,
        "shared_provenance": provenance,
        "revised_reports": [{"task": tid, "dependent_goals": _descendants(tid, tasks)} for tid in revisions],
    }


def remaining_work(scene, state, visible_prompt="", *, history=None):
    tasks = _task_map(scene)
    actionable = {g["task_id"]: g for g in state.get("actionable", [])}
    blocked = set(state.get("blocked_task_ids", [])) | set(state.get("public_conflict_blocked_task_ids", []))
    complete = set(state.get("completed_task_ids", [])) - set(actionable) - blocked
    goals = []
    unique_dossier = "Exactly one dossier satisfies all three pairs." in visible_prompt
    for tid, task in tasks.items():
        if tid in complete:
            continue
        active = actionable.get(tid)
        parents = task.get("depends_on", [])
        unmet = [p for p in parents if p not in complete]
        goal = {
            "task": tid, "status": ("ready" if active else "blocked" if tid in blocked or unmet else "pending"),
            "goal": _semantic_goal(task, tasks, unique_dossier=unique_dossier),
            "outputs": _fields(task),
            "sources": task.get("source_ids", []),
            "requires": {p: _fields(tasks.get(p, {})) for p in parents},
        }
        if ("count of distinct logged observations" in visible_prompt.casefold()
                and any(n.get("op") == "group_count" for n in task.get("operator_chain", []))
                and any("observation_id" in _fields(tasks.get(p, {})) for p in parents)):
            goal["user_constraint"] = "Count distinct observation_id for the resolved entity, not multiplied joined rows."
        if unmet:
            goal["unmet_prerequisites"] = unmet
        if task.get("required_tools"):
            goal["reference_tools"] = task["required_tools"]
        if active:
            # Ready repair goals are opportunities, not teacher action labels.
            if active.get("known_identifiers"):
                goal["known_identifiers"] = active["known_identifiers"]
            if active.get("required_parent_fields"):
                goal["requires"].update(active["required_parent_fields"])
            if active.get("target_fields") and active["target_fields"] != goal["outputs"]:
                goal["target_fields"] = active["target_fields"]
            if active.get("tools"):
                goal["reference_tools"] = active["tools"]
            if active.get("kind") == "repair" and history is not None:
                from train_maestro.policy.evidence_reference import repair_reference
                repair = repair_reference(active, task, tasks, history)
                if repair:
                    goal["repair_reference"] = repair
        goals.append(goal)
    # Preserve capability/schema for every publicly available source, even
    # alternatives outside the reference DAG. Never include raw source rows.
    sources = (scene.get("world") or {}).get("sources", {})
    catalog = {}
    for public in scene.get("public", {}).get("available_source_descriptions", []):
        sid = public["source_id"]
        source = sources.get(sid, {})
        access = source.get("access_policy") or {"mode": public.get("access_mode", "unknown")}
        modality = public.get("modality_hint")
        entry = {}
        # Only drop public metadata when the actual visible source listing
        # contains the same ID/modality/access mode. Unknown prompt layouts
        # keep those fields. Extra access attributes are never discarded.
        line = f"- {sid} [{modality}, {access.get('mode')}]:"
        if not any(x.startswith(line) for x in visible_prompt.splitlines()):
            entry.update(modality=modality, access_mode=access.get("mode"))
        entry.update({k: v for k, v in access.items() if k != "mode"})
        if source.get("schema"):
            entry["fields"] = source["schema"]
        public_access = public.get("evidence_access")
        if isinstance(public_access, dict):
            if public_access.get("strategy"):
                entry["acquisition_strategy"] = public_access["strategy"]
            steps = [x["tool"] for x in public_access.get("tool_steps", []) if x.get("tool")]
            if not steps and public_access.get("tool"):
                steps = [public_access["tool"]]
            if steps:
                entry["reference_tools"] = steps
        # Generic fictional-world labels convey no source-specific access
        # restriction. Preserve exceptional evidence kinds and independence.
        kind = source.get("evidence_kind")
        if kind and kind not in {"fictional_project_and_event_facts", "fictional_relation_facts"}:
            entry["evidence_kind"] = kind
        if source.get("independence_note"):
            entry["independence_note"] = source["independence_note"]
        catalog[sid] = entry
    return {
        "reference_can_complete": bool(state.get("can_complete")),
        "max_parallel_tasks": state.get("max_parallel_tasks"),
        "goals": goals,
        "source_contracts": catalog,
    }
