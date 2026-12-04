"""Literal public evidence witnesses for joint constraints and historical lookups."""
from __future__ import annotations

from collections import defaultdict
import json
import re

from environment.identifiers import PUBLIC_IDENTIFIER
from environment.trajectory_synthesis.main.action.contract import public_identifier_join
from environment.evidence_intervention.orchestration.action_binding import _mentions, mentions_field

from .thinking_context import REPAIR, _by_task, _literal, _report_key, _report_name, _safe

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
        if not (mentions_field(instruction, "case_id")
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



def joint_repair_witnesses(selected, tasks, scene, reports, anchored, assessment, public):
    """Recompute an unresolved joint ID constraint from received lists.

    The frozen join contract only checks operand scope. Every operand must
    map to a unique complete report, with the actual source scope named in
    its public assignment. No expected identifier or future result is read.
    """
    if scene is None or not any(opt["operation"] in REPAIR for opt in selected):
        return []
    visible_focus = assessment + "\n" + "\n".join(
        t["task_instruction"] + "\n" + t["context"] for t in tasks
    )
    if not re.search(r"\b(?:unique|uniqueness|non.unique|single (?:matching )?(?:candidate|identifier|dossier))\b",
                     visible_focus, re.I):
        return []
    if not re.search(r"\b(?:joint|intersect\w*|overlap\w*|common|candidate sets|candidate lists)\b",
                     visible_focus, re.I):
        return []
    graph = {t["task_id"]: t for t in scene["macro_graph"]["tasks"]}
    repairing = {opt["task_id"] for opt in selected if opt["operation"] in REPAIR
                 and "case_id" in opt["target_fields"]}
    by_task = _by_task(anchored)
    output, seen = [], set()
    for target in graph.values():
        parents = target.get("depends_on", [])
        if not 2 <= len(parents) <= 5 or not repairing.intersection(parents):
            continue
        delivered, locations = {}, []
        for parent in parents:
            contract = graph.get(parent, {})
            if contract.get("outputs", {}).get("typed_relation") != ["case_id"]:
                break
            sources = contract.get("source_ids", [])
            if not sources:
                break
            def matches(report):
                return (bool(_case_list(report)) and
                        all(_mentions(report["task"], sid) for sid in sources))
            # Prefer the anchored identity; if unavailable, only a unique
            # matching actual public assignment can supply an operand.
            report = by_task.get(parent)
            if report is None:
                candidates = [r for r in reports if matches(r)]
                if len(candidates) != 1:
                    break
                report = candidates[0]
            if not matches(report) or _report_key(report) in locations:
                break
            delivered[parent] = {"finish_result": {"result": report["result"]}}
            locations.append(_report_key(report))
        if len(delivered) != len(parents):
            continue
        witness = public_identifier_join(target, delivered)
        if witness is None:
            continue
        common = witness["shared_identifiers"]
        if len(common) == 1 or len(common) > 12:
            continue
        locs = ", ".join(f"R{r}/report {n} ({len(ids)} IDs)"
                         for (r, n), ids in zip(locations, witness["input_identifier_sets"]))
        line = (f"- Complete returned case_id lists ({locs}) intersect at "
                + _literal(common) + f" ({len(common)} common identifiers). "
                "The requested unique identification remains unresolved; "
                "the overlap alone does not identify an incorrect report.")
        if len(line) <= 650 and _safe(line, public) and line not in seen:
            seen.add(line)
            output.append(line)
    return output[:3]


def literal_identifier_list(result):
    """Recognize complete, explicitly returned identifier-only lists.

    An identifier mention in prose is not a complete set. Counted prose
    must match its count; structured rows must contain only case_id values.
    """
    token = r"(?:Dossier|Case|Entry|PRJ|ENT|EVT|OBS|MK|RK|KEY[12])-[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*"
    listing = token + r"(?:\s*(?:,\s*(?:and\s+)?|and\s+)" + token + r")*"
    text = result.strip()
    if re.fullmatch(listing + r"[.]?", text, re.I):
        ids = PUBLIC_IDENTIFIER.findall(text)
    else:
        match = re.fullmatch(
            r"(?:The current task returned\s+)?"
            r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
            r"\s+(?:(?:survey|research|biographical)\s+)?(?:case identifiers?|dossiers?|cases?)"
            r"(?:\s+match (?:both|the two|all three) (?:[A-Za-z]+\s+)?clues)?"
            r":\s*(" + listing + r")[.]?", text, re.I)
        if match:
            ids = PUBLIC_IDENTIFIER.findall(match[2])
            words = "one two three four five six seven eight nine ten".split()
            count = int(match[1]) if match[1].isdigit() else words.index(match[1].lower()) + 1
            if count != len(ids):
                return None
        else:
            try:
                rows = json.loads(text)
            except (ValueError, TypeError):
                return None
            if not isinstance(rows, list) or not rows:
                return None
            ids = []
            for row in rows:
                values = row.get("values") if isinstance(row, dict) else None
                if (not isinstance(values, dict) or set(values) != {"case_id"}
                        or not isinstance(values["case_id"], str)
                        or not re.fullmatch(token, values["case_id"], re.I)):
                    return None
                ids.append(values["case_id"])
    if not ids or len(set(ids)) != len(ids):
        return None
    return ids


def _case_list(report):
    ids = literal_identifier_list(report["result"])
    if (report["status"] != "done" or not ids
            or not mentions_field(report["task"], "case_id")
            or not all(re.fullmatch(r"(?:Dossier|Case|Entry)-[A-Za-z0-9-]+", v, re.I) for v in ids)):
        return None
    return ids


def _single_result(report):
    ids = literal_identifier_list(report["result"])
    return ids[0] if report["status"] == "done" and ids and len(ids) == 1 else None


def _lookup_uses(instruction, key):
    return (_mentions(instruction, key) and
            bool(re.search(r"\b(?:query|lookup|look up|crosswalk|using|use|match|filter)\b", instruction, re.I)))


def historical_witnesses(reports, public):
    """Replay only explicit public lookup chains and complete list overlaps.

    A historical returned value remains a reported assertion. Overlap
    is recomputed on complete lists from one earlier round and linked
    to a later explicit case_id lookup for that same unique identifier.
    Never assert that the later report's execution was correct.
    """
    edges, overlaps, seen = [], [], set()
    by_round = defaultdict(list)
    for report in reports:
        ids = _case_list(report)
        if ids:
            by_round[report["round"]].append((report, ids))
    for child in reports:
        output = _single_result(child)
        if not output:
            continue
        earlier = [r for r in reports if r["round"] < child["round"]]
        parents = [r for r in earlier if _single_result(r) and
                   _single_result(r) != output and _lookup_uses(child["task"], _single_result(r))]
        if parents:
            latest = max(r["round"] for r in parents)
            parents = [r for r in parents if r["round"] == latest]
            if len(parents) == 1:
                parent = parents[0]
                key = _single_result(parent)
                line = (f"- {_report_name(parent)} returned {key}; "
                        f"{_report_name(child)} requested a lookup using that key and returned {output}.")
                if _safe(line, public) and line not in seen:
                    edges.append((child["round"], line))
                    seen.add(line)
        if not mentions_field(child["task"], "case_id"):
            continue
        for rnd in sorted(by_round, reverse=True):
            batch = by_round[rnd]
            if rnd >= child["round"] or not 2 <= len(batch) <= 5:
                continue
            common = sorted(set.intersection(*(set(ids) for _, ids in batch)))
            if len(common) != 1 or not _lookup_uses(child["task"], common[0]):
                continue
            locs = ", ".join(f"R{r['round']}/report {r['slot']} ({len(ids)} IDs)"
                             for r, ids in batch)
            line = (f"- Returned case_id lists ({locs}) intersect at {common[0]}; "
                    f"{_report_name(child)} requested that key and returned {output}.")
            if _safe(line, public) and line not in seen:
                overlaps.append((child["round"], line))
                seen.add(line)
            break
    return ([line for _, line in sorted(sorted(edges, reverse=True)[:4])],
            [line for _, line in sorted(sorted(overlaps, reverse=True)[:2])])


def direct_result_evidence(reports, public, decision_text, covered_slots, current_contexts,
                           *, relevant_slots=(), required_fields=()):
    """Public Result fallback even if the frozen claim parser abstained.

    Keep complete literal lists/singletons; a long prose result may contribute
    an exact, explicitly marked excerpt, not a guessed normalized fact.
    """
    options = []
    for report in reports:
        result = report["result"].strip()
        if (report["status"] not in {"done", "partial"} or result in {"", "-", "(no result)"}
                or _report_key(report) in covered_slots):
            continue
        ids = literal_identifier_list(result)
        direct = any(_has_complete_result(c, result) for c in current_contexts)
        key_mentions = sum(_mentions(decision_text, k) for k in (ids or []))
        if not (direct or key_mentions or _report_key(report) in relevant_slots
                or any(mentions_field(report["task"], f) for f in required_fields)):
            continue
        if ids and len(ids) <= 12:
            content = _literal(ids) if len(ids) > 1 else ids[0]
            line = f"- {_report_name(report)} Result: {content}."
            kind = "literal_result"
        elif len(result) <= 280:
            line = f"- {_report_name(report)} Result: " + _literal(result) + "."
            kind = "result_excerpt"
        else:
            cut = result[:240].rsplit(" ", 1)[0]
            if len(cut) < 40:
                continue
            line = f"- {_report_name(report)} Result excerpt: " + _literal(cut) + " [excerpt]."
            kind = "result_excerpt"
        if report["status"] == "partial":
            line += " (partial delivery)"
        if _safe(line, public):
            options.append(((not direct, -key_mentions, -report["round"], report["slot"]), line, kind))
    return [(line, kind) for _, line, kind in sorted(options)[:4]]


def _operator_summary(scene, operands, expected, public):
    """Replay the existing terminal IR, summarize operations rather than cells.

    Counts are computed on the actual intermediate relations. group_count
    counts rows; the summary never silently equates row count with
    distinct IDs. The enclosing public goal replay checks the count contract.
    Unsupported or oversized summaries abstain, never truncate evidence.
    """
    from environment.task_construction.execution.program_ir import Relation, _apply
    from environment.evidence_semantics.support_trace import trace_support
    trace = trace_support(scene, operands, expected)
    graph = scene["macro_graph"]
    tasks = {t["task_id"]: t for t in graph["tasks"]}
    terminal = tasks[graph["terminal_task_id"]]
    tables = {}
    for owner, node in zip(terminal["depends_on"], terminal["external_inputs"]):
        fields = tasks[owner]["outputs"]["typed_relation"]
        tables[node] = Relation(tuple(fields), tuple(
            {"values": row, "support": (owner,)} for row in operands[owner]))
    lines = []
    derived_fields = set()
    for step in terminal["operator_chain"]:
        inputs = [tables[k] for k in step["inputs"]]
        out = _apply(step, inputs)
        tables[step["id"]] = out
        op = step["op"]
        if op == "join":
            left, right = step["left_on"], step["right_on"]
            if not all(mentions_field(public, field) for field in (left, right)):
                return None
            keys = left if left == right else left + " and " + right
            noun = "row" if len(out.rows) == 1 else "rows"
            lines.append(f"Matching the returned records on {keys} yields {len(out.rows)} compatible {noun}.")
        elif op in {"filter_eq", "filter_gte"}:
            field, value = step["field"], step["value"]
            if not mentions_field(public, field) or not _mentions(public, str(value)):
                return None
            condition = "equals" if op == "filter_eq" else "is at least"
            lines.append(f"Filtering where {field} {condition} {_literal(value)} retains "
                         f"{len(out.rows)} of {len(inputs[0].rows)} rows.")
        elif op == "unique":
            lines.append(f"Removing duplicate rows on the retained fields leaves {len(out.rows)} distinct rows.")
        elif op == "group_count":
            field = step["field"]
            if not mentions_field(public, field) or len(out.rows) > 8:
                return None
            # The goal replay establishes the count contract; report only
            # actual group_count outputs, not an invented annual breakdown.
            counts = "; ".join(f"{_literal(row['values'][field])}: {row['values']['count']}"
                               for row in out.rows)
            lines.append(f"Counting qualifying rows by {field} gives {counts}.")
        elif op == "goal_compute":
            kind = step["goal_operation"]["op"]
            fields = (["latitude_a", "longitude_a", "latitude_b", "longitude_b"]
                      if kind == "geographic_distance" else step["input_fields"])
            if len(out.rows) > 8 or not all(
                    f in derived_fields or mentions_field(public, f) for f in fields):
                return None
            values = []
            for row in out.rows:
                item = row["values"]
                arguments = ", ".join(f"{f}={_literal(item[f])}" for f in fields)
                values.append(arguments + " gives " + _literal(item[step["output_field"]]))
            operation = kind.replace("_", " ")
            if kind == "arithmetic":
                operation = step["goal_operation"]["function"].replace("_", " ")
            lines.append(f"Applying {operation}: " + "; ".join(values) + ".")
            derived_fields.add(step["output_field"])
        elif op not in {"project", "goal_format"}:
            return None
    if [row["values"] for row in tables[terminal["program_node_id"]].rows] != expected:
        return None
    if any(len(line) > 1000 or not _safe(line, public) for line in lines):
        return None
    return lines, trace


def completion_operation_evidence(proof, action, reports, public, *, scene, anchored, diagnostics=None):
    """Return a verified, compact completion explanation and consumed slots.

    Nothing is emitted from the certificate alone: bind all operands to
    complete public report parses and rerun the terminal operations. For
    invariance, only statements identical across every revalidated public
    hypothesis may be asserted. Do not use hidden expected values as inputs.
    """
    from .intervention_thinking import _bind_support_operands
    from environment.evidence_semantics.support import (
        answer_text, prove_public_invariance, solve_public_goal,
    )
    def fail(reason):
        if diagnostics is not None:
            diagnostics["status"] = reason
        return None

    if not (scene and proof.get("support_certificate") and proof.get("expected")
            and proof.get("completion_route") == "main_local"):
        return fail("no_local_support_certificate")
    try:
        bound = _bind_support_operands(proof, reports, scene=scene, anchored=anchored)
        if bound is None:
            return fail("operand_binding_failed")
        received, slots = bound
        expected = proof["expected"]
        if answer_text(expected) != action["params"]["answer"]:
            return fail("answer_mismatch")
        invariant = proof.get("basis") == "public_goal_hypothesis_invariance"
        if invariant:
            rebuilt = prove_public_invariance(scene, received, set(proof.get("bypassed_repairs", [])))
            if rebuilt != proof:
                return fail("invariance_replay_mismatch")
            hypotheses = rebuilt["public_hypothesis_operands"]
        else:
            rebuilt = solve_public_goal(scene, received)
            if (not rebuilt.get("completion_supported")
                    or rebuilt.get("expected") != expected
                    or rebuilt.get("public_operands") != proof["public_operands"]
                    or rebuilt.get("support_certificate") != proof["support_certificate"]):
                return fail("support_replay_mismatch")
            hypotheses = [rebuilt["public_operands"]]
        if not hypotheses:
            return fail("no_public_hypotheses")
        summaries = [_operator_summary(scene, operands, expected, public) for operands in hypotheses]
        if any(summary is None for summary in summaries):
            return fail("unsupported_or_unbound_operator_summary")
        if summaries[0][1] != proof["support_certificate"]:
            return fail("certificate_mismatch")
        lines = [line for line in summaries[0][0]
                 if all(line in summary[0] for summary in summaries[1:])]
        # Include the actual returned operand locations and sizes. Their
        # roles are not inferred from private record names or task IDs.
        locs = ", ".join(f"{_report_name(slots[owner])} ({len(rows)} {'row' if len(rows) == 1 else 'rows'})"
                         for owner, rows in hypotheses[0].items())
        prefix = "Use the received operands from " + locs + "."
        if invariant:
            prefix += " Evaluate the reported alternatives without treating either as established."
        answer = _literal(expected[0]["answer"]) if len(expected) == 1 and "answer" in expected[0] else _literal(expected)
        conclusion = "The requested computation supports " + answer + "; further retrieval is unnecessary."
        output = [prefix, *lines, conclusion]
        if not all(len(line) <= 1000 and _safe(line, public) for line in output):
            return fail("unsafe_or_oversized_summary")
        if diagnostics is not None:
            diagnostics["status"] = "replayed"
        return output, {_report_key(report) for report in slots.values()}
    except (KeyError, TypeError, ValueError, IndexError):
        return fail("operator_replay_error")
