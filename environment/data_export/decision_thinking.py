"""Deterministic semi-structured Thinking from audited decision supervision.

No LLM, synthetic naturalization, Critic, or revision loop. The existing
reviewed action explanation is reused as the assessment, not independently
generated reasoning. Add only public-anchored claim relations and bound
dispatch obligations; never serialize private evaluator state or Gold.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from .audit import audit_output
from .decision_supervision import VIEW
from .private_context import CLAIM_FILE, SCENE_FILE, verify_private_context
from .source_io import digest, read_jsonl
from environment.untrusted.inspection.visible_claim_extraction import extract_visible_claims
from environment.untrusted.orchestration.action_binding import bind_tasks, _mentions
from environment.trusted.main.task_contract import public_identifier_join
from environment.untrusted.runtime.evidence_operators import align_claims

SCHEMA = "maestro.structured_decision_analysis.v2"
OPERATION = {
    "verify_conflicting_evidence": "Verify disputed evidence",
    "retry_missing_evidence": "Retry missing evidence",
    "complete_partial_evidence": "Complete partial evidence",
    "refresh_dependent_evidence": "Refresh dependent evidence",
    "recheck_prior_evidence": "Recheck earlier evidence",
    "retrieve_required_evidence": "Retrieve required evidence",
    "derive_from_returned_evidence": "Derive from returned evidence",
}
REPAIR = set(OPERATION) - {"retrieve_required_evidence", "derive_from_returned_evidence"}
_ID = re.compile(r"\b(?:Dossier|PRJ|ENT|EVT|OBS|Case|Entry|MK|RK|KEY[12])-[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*\b|\broute:[A-Za-z0-9]+\b", re.I)
_PRIVATE = re.compile(r"</?think>|<\|[^>]*\|>|\b(?:oracle|gold answer|ground truth label|teacher-only|fault injection|private state|macro graph|work_[A-Za-z0-9_]+|reference action|supplied (?:next )?action|critic feedback|review feedback|previous review|previous draft)\b", re.I)
_ATTEMPT = re.compile(r"(?m)^\[Attempt (\d+)\]\s+.*$")
_SLOT = re.compile(r"(?m)^  \[(\d+)\]\s+\S+\s+([A-Za-z_?]+)\s+\| Model:.*$")
_FIELD = re.compile(r"(?m)^ *[├└]─ (Task|Result|Summary|Trace summary):[ \t]*")
_TYPED = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")
_HISTORY_START = "==== SUBTASK HISTORY ===="
_HISTORY_END = "==== AVAILABLE TOOLS (for SubAgents) ===="
_QUESTION_START = "==== QUESTION ===="


def _hash_json(value):
    # Preserve the previous Pilot's deterministic selection order.
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                             separators=(",", ":")).encode()).hexdigest()


def _index(rows, key):
    out = {}
    for row in rows:
        k = key(row)
        if k in out:
            raise ValueError("duplicate_structured_analysis_identity")
        out[k] = row
    return out


def public_sections(prompt):
    text = prompt[0]["content"]
    if not all(marker in text for marker in (_QUESTION_START, _HISTORY_START, _HISTORY_END)):
        raise ValueError("unsupported_public_prompt_format")
    _, rest = text.split(_QUESTION_START, 1)
    question, rest = rest.split(_HISTORY_START, 1)
    history = rest.split(_HISTORY_END, 1)[0]
    return question.strip(), history.strip()


def public_reports(history):
    """Recover round/slot and exact Task/Result/Summary strings, no private IDs."""
    attempts = list(_ATTEMPT.finditer(history))
    reports = []
    for i, batch in enumerate(attempts):
        body = history[batch.end():attempts[i + 1].start() if i + 1 < len(attempts) else len(history)]
        body = body.split("\n---\nSummary:", 1)[0]
        slots = list(_SLOT.finditer(body))
        for j, slot in enumerate(slots):
            text = body[slot.end():slots[j+1].start() if j+1 < len(slots) else len(body)]
            marks = list(_FIELD.finditer(text))
            fields = {m[1]: text[m.end():marks[k+1].start() if k+1 < len(marks) else len(text)].strip()
                      for k, m in enumerate(marks)}
            result = fields.get("Result", "")
            if result.startswith('"') and result.endswith('"'):
                result = result[1:-1]
            reports.append({"round": int(batch[1]), "slot": int(slot[1]),
                            "status": slot[2], "task": fields.get("Task", ""),
                            "result": result, "summary": fields.get("Summary", "")})
    return reports


def _claim_key(c):
    return (c["subject"], c["attribute"], c["valid_scope"],
            type(c["value"]).__name__, repr(c["value"]), c["surface"])


def anchor_claims(snapshot, reports, decision_round):
    """Re-extract on the exact public slot and match frozen claim nodes.

    Private source/field names may guide the parser but are never emitted
    unless the parser finds the same claim in the actual earlier report.
    Ambiguous slot matches abstain. No private lineage/Gold labels copied.
    """
    nodes = (snapshot or {}).get("claim_nodes", [])
    by_round = defaultdict(list)
    for node in nodes:
        if not 1 <= node["observed_in_round"] < decision_round:
            raise ValueError("structured_analysis_future_claim")
        by_round[node["observed_in_round"]].append(node)
    slots = defaultdict(list)
    for report in reports:
        rnd = report["round"]
        if not 1 <= rnd < decision_round:
            raise ValueError("structured_analysis_future_report")
        candidates = by_round[rnd]
        if not candidates:
            continue
        fields = sorted({c["attribute"] for c in candidates} |
                        set(_TYPED.findall(report["task"])))
        sources = sorted({c["source_id"] for c in candidates
                          if c.get("source_id") and _mentions(report["task"], c["source_id"])})
        source = sources[0] if len(sources) == 1 else None
        claims, _ = extract_visible_claims(
            {"finish_result": {"status": report["status"], "result": report["result"],
                               "summary": report["summary"]}},
            output_fields=fields, source_id=source,
        )
        for c in claims:
            slots[(rnd, _claim_key(c))].append((report, c))
    anchored = {}
    for node in nodes:
        matches = slots.get((node["observed_in_round"], _claim_key(node)), [])
        if len(matches) != 1:
            continue
        report, claim = matches[0]
        # A source-scoped subject is only meaningful when its source
        # is explicitly named in this actual returned assignment.
        if claim["subject"].startswith("source:") and not _mentions(
                report["task"], claim["subject"].removeprefix("source:")):
            continue
        anchored[node["claim_id"]] = {
            "report": report, "claim": claim, "task_id": node["report_task_id"],
        }
    return anchored


def _location(item):
    report, claim = item["report"], item["claim"]
    return f"Round {report['round']}, report {report['slot']} {claim['surface']}"


def _literal(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _claim_line(item):
    claim = item["claim"]
    if claim["attribute"] == "identifier_present" and claim["value"] is True:
        content = "candidate identifier " + claim["subject"]
    else:
        content = (claim["subject"] + " / " + claim["attribute"]
                   + " = " + _literal(claim["value"]))
    return "- " + _location(item) + " reports " + content + "."


def _order(item):
    return (-item["report"]["round"], item["report"]["slot"],
            _claim_key(item["claim"]))


def _safe(text, public):
    if _PRIVATE.search(text):
        return False
    known = {m.group().casefold() for m in _ID.finditer(public)}
    return all(m.group().casefold() in known for m in _ID.finditer(text))


def _report_key(report):
    return report["round"], report["slot"]


def _report_name(report):
    return f"Round {report['round']}, report {report['slot']}"


def _by_task(anchored):
    """Only map a task to a slot when its independently anchored claims agree."""
    groups = defaultdict(dict)
    for item in anchored.values():
        report = item["report"]
        groups[item["task_id"]][_report_key(report)] = report
    return {tid: next(iter(group.values())) for tid, group in groups.items()
            if len(group) == 1}


def _shared_public_source(left, right):
    # Explicit fact references are public only when present on both actual
    # result surfaces. Never compare private evidence_origin_id metadata.
    a, b = left["claim"], right["claim"]
    refs = set(a.get("fact_refs", [])) & set(b.get("fact_refs", []))
    refs = sorted(r for r in refs if r in left["report"]["result"]
                  and r in right["report"]["result"])
    if refs:
        return "same cited fact reference " + refs[0]
    sid = a.get("source_id")
    if (sid and sid == b.get("source_id")
            and _mentions(left["report"]["task"], sid)
            and _mentions(right["report"]["task"], sid)):
        return "same named source " + sid
    return None


def evidence_relations(snapshot, anchored, relevant_ids, selected, public):
    """Use aligned public assertions, not hidden provenance or truth labels.

    Equal values indicate agreement, not independent corroboration. Different
    values are discrepancies even if the two reports share an origin.
    Preserve positive relationships and conflicts under separate budgets.
    """
    groups = defaultdict(list)
    seen = set()
    for edge in (snapshot or {}).get("claim_relations", []):
        left, right = anchored.get(edge["from"]), anchored.get(edge["to"])
        if left is None or right is None:
            continue
        if selected and not ({left["task_id"], right["task_id"]} & relevant_ids):
            continue
        a, b = left["claim"], right["claim"]
        if not align_claims(a, b)["comparable"]:
            continue
        key = tuple(sorted((edge["from"], edge["to"])))
        same_slot = _report_key(left["report"]) == _report_key(right["report"])
        prefix = "- " + a["subject"] + " / " + a["attribute"] + ": "
        # Do not rely on the edge label to decide equality. The producer
        # calls different-origin conflicts 'contradicts', not 'contradiction';
        # same-origin pairs can also disagree.
        if a["value"] != b["value"]:
            line = (prefix + _literal(a["value"]) + " (" + _location(left) + ") != "
                    + _literal(b["value"]) + " (" + _location(right)
                    + "); disagreement unresolved.")
            kind = "conflict"
        elif same_slot:
            # Result/Summary repetition in one report is not an independent
            # observation. Do not spend the normal relation budget on it.
            continue
        else:
            line = (prefix + _literal(a["value"]) + " is reported by both "
                    + _location(left) + " and " + _location(right)
                    + "; agreement, not proof of independent verification.")
            kind = "agreement"
        if len(line) <= 450 and _safe(line, public) and line not in seen:
            groups[kind].append((line, key))
            seen.add(line)
        shared = None if same_slot else _shared_public_source(left, right)
        if shared:
            line = ("- " + _location(left) + " and " + _location(right)
                    + " refer to the " + shared
                    + "; do not count these as independent confirmations.")
            if len(line) <= 350 and _safe(line, public) and line not in seen:
                groups["shared_source"].append((line, key))
                seen.add(line)

    # Same-subject dependency links only if the actual downstream instruction
    # explicitly names the parent field or subject. Same entity alone is not
    # proof that a value was used, nor is dependency a truth judgment.
    for edge in (snapshot or {}).get("claim_dependency_edges", []):
        left = anchored.get(edge["parent_claim_id"])
        right = anchored.get(edge["child_claim_id"])
        if left is None or right is None:
            continue
        if selected and not ({left["task_id"], right["task_id"]} & relevant_ids):
            continue
        a, b = left["claim"], right["claim"]
        if (a["subject"] != b["subject"] or _report_key(left["report"]) >= _report_key(right["report"])
                or left["report"]["round"] >= right["report"]["round"]):
            continue
        if not (_mentions(right["report"]["task"], a["attribute"])
                or _mentions(right["report"]["task"], a["subject"])):
            continue
        line = (f"- {_location(left)} ({a['attribute']}) and {_location(right)} "
                f"({b['attribute']}) concern {a['subject']}; "
                "the later task references the earlier subject or field.")
        if len(line) <= 350 and _safe(line, public) and line not in seen:
            groups["dependency"].append((line, (edge["parent_claim_id"], edge["child_claim_id"])))
            seen.add(line)
    limits = {"conflict": 4, "agreement": 3, "shared_source": 2, "dependency": 3}
    return {k: sorted(groups[k])[:cap] for k, cap in limits.items()}


def _has_complete_result(context, result):
    """A literal result must end at a public context delimiter, not a prefix."""
    if not result:
        return False
    needle = "Previously returned result: " + result
    for match in re.finditer(re.escape(needle), context):
        tail = context[match.end():].lstrip()
        if not tail or tail.startswith(("; Sub-Agent summary:", "Earlier returned group ",
                                        "Current evidence need:", "Previously reported identifiers:",
                                        "Specific public claim to recheck:",
                                        "Identifiers visible in the earlier returned handoff:")):
            return True
    return False


def joint_witnesses(selected, tasks, scene, reports, anchored, public):
    """Reuse the existing literal case_id overlap witness.

    The selected local join contract is only a scope validator. All operands
    must be complete, distinct, done public Results, attached to the actual
    selected assignment. No hidden rows or future result is accessed.
    """
    if scene is None:
        return []
    graph = {t["task_id"]: t for t in scene["macro_graph"]["tasks"]}
    by_task = _by_task(anchored)
    witnesses = []
    for slot, (option, assignment) in enumerate(zip(selected, tasks), 1):
        target = graph.get(option["task_id"])
        if not target:
            continue
        instruction = assignment["task_instruction"]
        if not (_mentions(instruction, "case_id")
                and re.search(r"\b(?:match|join|intersect|overlap|intersection|common)\b", instruction, re.I)):
            continue
        parents = target.get("depends_on", [])
        if not 2 <= len(parents) <= 5:
            continue
        context = assignment["context"]
        delivered, locations = {}, []
        # First use independently anchored parent-slot identity. For bare
        # identifier lists with no claim nodes, require the ordered public
        # context group and the exact untruncated returned Result.
        for index, parent in enumerate(parents, 1):
            report = by_task.get(parent)
            if report is None:
                marker = f"Earlier returned group {index}."
                if marker not in context:
                    break
                group = context.split(marker, 1)[1].split("Earlier returned group ", 1)[0]
                candidates = [r for r in reports if r["result"] and
                              _has_complete_result(group, r["result"])]
                if len(candidates) != 1:
                    break
                report = candidates[0]
            if (report["status"] != "done" or not report["result"]
                    or not _has_complete_result(context, report["result"])
                    or _report_key(report) in locations):
                break
            delivered[parent] = {"finish_result": {"result": report["result"]}}
            locations.append(_report_key(report))
        if len(delivered) != len(parents):
            continue
        witness = public_identifier_join(target, delivered)
        if witness is None:
            continue
        shared = witness["shared_identifiers"]
        if len(shared) > 12:
            continue
        groups = ", ".join(f"R{r}/report {n}" for r, n in locations)
        line = (f"- For dispatch {slot}, intersect the complete returned case_id lists "
                f"({groups}): " + _literal(shared)
                + f" ({len(shared)} common identifiers). This is an overlap of reported lists, not a verified final answer.")
        if len(line) <= 650 and _safe(line, public):
            witnesses.append(line)
    return witnesses[:3]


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


def construct(row, label, snapshot, *, scene=None):
    """Return one analysis and diagnostics; a guard failure never changes Action."""
    action = row["reference_action"]
    base = {"schema": SCHEMA, "decision_id": row["decision_id"],
            "scene_id": row["scene_id"], "source": row["source"],
            "state_type": row["state_type"],
            "input_sha256": _hash_json([row["prompt"], action])}
    def rejected(reason):
        return {**base, "status": "requires_review", "reason": reason}
    if not row["eligible_by_deterministic_checks"]:
        return rejected("reference_not_eligible")
    state = label["reward_state"]
    rnd = row["decision_round"]
    if (label["decision_id"] != row["decision_id"] or label["scene_id"] != row["scene_id"]
            or label["case_id"] != row["case_id"] or label["reference_action"] != action
            or state["decision_round"] != rnd or state.get("scorable") is not True):
        raise ValueError("structured_analysis_label_mismatch")
    if rnd > 1 and (snapshot is None or snapshot["task_id"] != row["scene_id"]
                    or snapshot["round_sample_id"] != row["case_id"]
                    or snapshot["main_can_act_from_round"] != rnd):
        raise ValueError("structured_analysis_snapshot_mismatch")
    try:
        question, history = public_sections(row["prompt"])
    except ValueError:
        return rejected("unsupported_public_prompt_format")
    public = question + "\n" + history
    reports = public_reports(history)
    if rnd == 1:
        if history != "No subtasks completed yet." or reports:
            return rejected("initial_history_not_empty")
    elif not reports:
        return rejected("public_history_not_parsed")
    if not _safe(action["reasoning"], public):
        return rejected("unsafe_existing_assessment")
    selected = []
    tasks = action["params"].get("tasks", [])
    if action["action"] == "delegate_task":
        binding = bind_tasks(tasks, state)
        if not binding["valid"] or state.get("can_complete"):
            return rejected("action_binding_failed")
        selected = binding["selected"]
        if any(opt["operation"] not in OPERATION for opt in selected):
            return rejected("unknown_bound_operation")
    elif action["action"] == "complete":
        if not state.get("can_complete") or action["params"]["answer"] != state.get("expected_completion_answer"):
            return rejected("completion_not_state_verified")
    else:
        return rejected("unsupported_action")

    anchored = anchor_claims(snapshot, reports, rnd)
    relevant_ids = {opt["task_id"] for opt in selected}
    relevant_ids.update(parent for opt in selected for parent in opt.get("required_parent_fields", {}))
    repairing = {opt["task_id"] for opt in selected if opt["operation"] in REPAIR}
    # Project relations from independently re-anchored public assertions.
    groups = evidence_relations(snapshot, anchored, relevant_ids, selected, public)
    relations = [item for group in groups.values() for item in group]
    joints = joint_witnesses(selected, tasks, scene, reports, anchored, public)
    requirements, progress = progress_lines(question, reports, anchored, selected, tasks, groups, public)
    used = {cid for _, pair in groups["conflict"] + groups["agreement"] for cid in pair}
    candidates = [(cid, item) for cid, item in anchored.items()
                  if cid not in used and (not selected or item["task_id"] in relevant_ids)]
    # Avoid unrelated long candidate lists. Prefer fields that the selected
    # task needs, or claims explicitly mentioned by the reviewed assessment.
    fields = {field for opt in selected for field in opt["target_fields"]}
    fields.update(field for opt in selected for fs in opt.get("required_parent_fields", {}).values() for field in fs)
    candidates.sort(key=lambda pair: (
        0 if pair[1]["claim"]["attribute"] in fields else 1,
        0 if _mentions(action["reasoning"], pair[1]["claim"]["subject"]) else 1,
        _order(pair[1]), pair[0]))
    claims = []
    for cid, item in candidates:
        line = _claim_line(item)
        if len(line) <= 300 and _safe(line, public) and line not in claims:
            claims.append(line)
        if len(claims) >= 6:
            break

    lines = []
    if requirements:
        lines.extend(["Task requirements:", *requirements])
    if rnd == 1:
        lines.extend(["Planning:", "- Use the supplied question and initial observations; no Sub-Agent reports yet."])
    else:
        if claims:
            lines.extend(["Reported evidence:", *claims])
        if relations or joints:
            lines.extend(["Evidence relations:", *[line for line, _ in relations], *joints])
    if progress:
        lines.extend(["Task progress:", *progress])
    # Already reviewed, public-grounded decision rationale supplies semantic
    # reasoning that the conservative claim parser cannot reconstruct (e.g.
    # arithmetic, set intersections, scope constraints, missing records).
    # This is deliberate reuse, not a second independent reasoning judgment.
    lines.extend(["Assessment:", "- " + action["reasoning"].strip()])
    repair_needs = []
    if selected:
        lines.append("Dispatch:")
        for i, (opt, task) in enumerate(zip(selected, tasks), 1):
            operation = opt["operation"]
            focus = list(opt["target_fields"])
            source = list(opt["source_ids"])
            # A field or source is only a planned obligation, not a returned
            # finding. Binding already requires these names in the instruction.
            if not all(_mentions(task["task_instruction"], field) for field in focus + source):
                return rejected("dispatch_scope_not_bound")
            line = f"- {i}. {OPERATION[operation]}: " + ", ".join(focus)
            if source:
                line += "; sources: " + ", ".join(source)
            elif operation in {"verify_conflicting_evidence", "derive_from_returned_evidence"}:
                line += "; use the returned evidence"
            if task["tools"]:
                line += "; tools: " + ", ".join(task["tools"])
            lines.append(line + ".")
            required = sorted({f for fs in opt.get("required_parent_fields", {}).values() for f in fs
                               if _mentions(task["context"], f) or _mentions(task["task_instruction"], f)})
            if required:
                lines.append("  Input dependencies: " + ", ".join(required) + ".")
            if operation in REPAIR:
                marker = " Current evidence need: "
                need = task["context"].rsplit(marker, 1)[1].strip() if marker in task["context"] else ""
                if need and len(need) <= 650 and _safe(need, public) and need not in repair_needs:
                    repair_needs.append(need)
        if repair_needs:
            lines.extend(["Verification focus:", *["- " + n for n in repair_needs]])
        if repairing:
            lines.append("- Keep any work requiring unresolved evidence pending until that evidence is usable.")
        if len(selected) > 1:
            lines.append("- These selected tasks have no same-batch dependency; dispatch them together.")
        if repairing and any(opt["operation"] not in REPAIR for opt in selected):
            lines.append("- Advance the selected independent work while repairing the unresolved evidence.")
    else:
        lines.extend(["Completion:", "- Synthesize the requested outputs using the returned evidence and the derivation above."])
    thinking = "\n".join(lines)
    if not _safe(thinking, public):
        return rejected("unsafe_structured_analysis")
    return {**base, "status": "constructed", "thinking": thinking,
            "diagnostics": {
                "public_reports": len(reports), "anchored_claims": len(anchored),
                "emitted_claims": len(claims), "emitted_conflict_pairs": len(groups["conflict"]),
                "emitted_agreement_pairs": len(groups["agreement"]),
                "emitted_shared_source_pairs": len(groups["shared_source"]),
                "emitted_dependency_links": len(groups["dependency"]),
                "emitted_joint_witnesses": len(joints),
                "task_requirements": bool(requirements), "progress_statements": len(progress),
                "repair_focus_statements": len(repair_needs),
                "dispatch_width": len(selected), "mixed_repair_progress": bool(
                    repairing and any(opt["operation"] not in REPAIR for opt in selected)),
                "assessment_source": "existing_reviewed_action_reasoning",
            }}


def run(root, output, *, limit_per_state=None):
    root, output = Path(root).resolve(), Path(output).resolve()
    if limit_per_state is not None and limit_per_state < 1:
        raise ValueError("invalid_analysis_limit")
    if output == root or root in output.parents or output in root.parents or output.exists():
        raise ValueError("analysis_output_must_be_fresh_and_separate")
    audit_output(root, verify_manifest=True)
    verify_private_context(root, require_complete=True)
    rows = read_jsonl(root / VIEW)
    scenes = _index(read_jsonl(root / SCENE_FILE), lambda x: x["task_id"])
    labels = _index(read_jsonl(root / "private/decision_labels.jsonl"), lambda x: x["decision_id"])
    snapshots = _index(read_jsonl(root / CLAIM_FILE),
                       lambda x: (x["round_sample_id"], x["main_can_act_from_round"]))
    counts, selected = Counter(), []
    for row in sorted(rows, key=lambda r: _hash_json(r["decision_id"])):
        key = (row["source"], row["state_type"])
        if limit_per_state is not None and counts[key] >= limit_per_state:
            continue
        selected.append(row)
        counts[key] += 1
    signature = {
        "schema": SCHEMA, "input_manifest_sha256": digest(root / "manifest.json"),
        "input_view_sha256": digest(root / VIEW),
        "selection_sha256": _hash_json([r["decision_id"] for r in selected]),
        "limit_per_state": limit_per_state,
        "constructor_sha256": digest(Path(__file__)),
        "relation_and_witness_sha256": {
            "task_contract.py": digest(Path(__file__).resolve().parents[1] / "trusted/main/task_contract.py"),
            "visible_claim_extraction.py": digest(Path(__file__).resolve().parents[1] / "untrusted/inspection/visible_claim_extraction.py"),
            "evidence_operators.py": digest(Path(__file__).resolve().parents[1] / "untrusted/runtime/evidence_operators.py"),
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".structured-analysis-", dir=output.parent) as temp:
        stage = Path(temp) / "publication"
        stage.mkdir()
        audit_path = stage / "structured_analysis.jsonl"
        full_path = stage / "full_response_supervision.jsonl"
        distribution, reasons, coverage = Counter(), Counter(), defaultdict(Counter)
        with audit_path.open("w", encoding="utf-8") as audit, full_path.open("w", encoding="utf-8") as full:
            for row in selected:
                item = construct(row, labels[row["decision_id"]],
                                 snapshots.get((row["case_id"], row["decision_round"])),
                                 scene=scenes[row["scene_id"]])
                distribution[(row["source"], row["state_type"], item["status"])] += 1
                if item["status"] == "constructed":
                    diag = item["diagnostics"]
                    kind = row["state_type"]
                    coverage[kind]["rows_with_anchored_claims"] += bool(diag["anchored_claims"])
                    coverage[kind]["rows_with_emitted_claims"] += bool(diag["emitted_claims"])
                    coverage[kind]["rows_with_conflict_pairs"] += bool(diag["emitted_conflict_pairs"])
                    for metric in ("agreement_pairs", "shared_source_pairs", "dependency_links", "joint_witnesses"):
                        coverage[kind]["rows_with_" + metric] += bool(diag["emitted_" + metric])
                    coverage[kind]["rows_with_task_requirements"] += diag["task_requirements"]
                    coverage[kind]["rows_with_task_progress"] += bool(diag["progress_statements"])
                    coverage[kind]["rows_with_repair_focus"] += bool(diag["repair_focus_statements"])
                    coverage[kind]["mixed_repair_progress"] += diag["mixed_repair_progress"]
                    thinking = item.pop("thinking")
                    coverage[kind]["thinking_chars"] += len(thinking)
                    full.write(json.dumps({
                        "schema": SCHEMA, "decision_id": row["decision_id"],
                        "scene_id": row["scene_id"], "source": row["source"],
                        "state_type": row["state_type"], "prompt": row["prompt"],
                        "target": {"thinking": thinking, "action": row["reference_action"]},
                    }, ensure_ascii=False) + "\n")
                else:
                    reasons[item["reason"]] += 1
                audit.write(json.dumps(item, ensure_ascii=False) + "\n")
        constructed = sum(v for (_, _, status), v in distribution.items() if status == "constructed")
        hashes = {p.name: digest(p) for p in (audit_path, full_path)}
        report = {"schema": SCHEMA, "selected": len(selected),
                  "constructed": constructed, "requires_review": len(selected) - constructed,
                  "llm_calls": 0,
                  "distribution": [{"source": s, "state_type": k, "status": t, "count": n}
                                   for (s, k, t), n in sorted(distribution.items())],
                  "review_reasons": dict(reasons),
                  "coverage_by_state": {k: dict(v) for k, v in sorted(coverage.items())},
                  "file_sha256": hashes,
                  "limits": "Deterministic construction from reviewed action reasoning and conservative public claim anchors, not independently verified Thinking correctness. No hidden future values, training splits, tokenizer or live tools."}
        (stage / "manifest.json").write_text(json.dumps({**signature, "file_sha256": hashes}, indent=2) + "\n", encoding="utf-8")
        (stage / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if output.exists():
            raise ValueError("analysis_output_already_exists")
        stage.rename(output)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--limit-per-state", type=int)
    args = parser.parse_args(argv)
    print(json.dumps(run(args.input_dir, args.output_dir,
                         limit_per_state=args.limit_per_state), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
