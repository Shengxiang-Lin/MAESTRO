"""Deterministic, state-adaptive Thinking from audited decision supervision.

No LLM, synthetic naturalization, Critic, or revision loop. The existing
reviewed action explanation is reused as the assessment, not independently
generated reasoning. Add only public-anchored claim relations and bound
dispatch obligations; never serialize private evaluator state or Gold.
"""
from __future__ import annotations

from environment.identifiers import unknown_public_identifiers
from environment.evidence_intervention.orchestration.action_binding import bind_tasks, _mentions, mentions_field

# Keep the established import surface while each responsibility owns its implementation.
from .thinking_context import (
    SCHEMA, OPERATION, REPAIR, _hash_json, _index, public_sections, public_reports,
    _claim_key, anchor_claims, _location, _literal, _claim_line, _order, _safe,
    _report_key, _report_name, _by_task,
)
from .thinking_relations import _shared_public_source, evidence_relations
from .thinking_witnesses import (
    _has_complete_result, joint_witnesses, joint_repair_witnesses,
    literal_identifier_list, _case_list, _single_result, _lookup_uses,
    historical_witnesses, direct_result_evidence, completion_operation_evidence,
)
from .thinking_progress import output_goal_lines, progress_lines, dependency_impact_lines
from .intervention_thinking import render_impact, render_invariant_completion, render_scoped_omissions, render_alternative_support, render_sensitive_effect


def _render_reasoning(*groups):
    """Render grounded semantic units, not mandatory reasoning sections.

    Exact deduplication only: similar statements may carry different scope
    or provenance. Preserve the reviewed wording and literal evidence.
    """
    seen, paragraphs = set(), []
    duplicates = 0
    for group in groups:
        units = []
        for line in group:
            unit = line.strip().removeprefix("- ").strip()
            if not unit:
                continue
            if unit in seen:
                duplicates += 1
                continue
            seen.add(unit)
            units.append(unit)
        if units:
            paragraphs.append(" ".join(units))
    return "\n\n".join(paragraphs), duplicates


def _relevant_claim_ids(anchored, selected, action, question, completion):
    """Select public claims by bound field/owner, or explicit decision evidence.

    Completion certificates identify required operand cells, never text to
    copy. A cell is used only to select an independently re-anchored claim.
    Keep exact values with their subject and field, not name-only matches
    across unrelated records. Explicit goal/rationale references are a
    conservative fallback for historical and older completion contracts.
    """
    from collections import defaultdict
    required = defaultdict(set)
    for opt in selected:
        required[opt["task_id"]].update(opt["target_fields"])
        for parent, fields in opt.get("required_parent_fields", {}).items():
            required[parent].update(fields)
    cells = defaultdict(list)
    operands = completion.get("public_operands") or {}
    providers = completion.get("public_operand_bindings") or {}
    for owner, index, field in (completion.get("support_certificate") or {}).get("required_cells", []):
        rows = operands.get(owner, [])
        if 0 <= index < len(rows) and field in rows[index]:
            cells[(providers.get(owner, owner), field)].append(rows[index][field])
    # Only use the user's question, not the unqueried source catalogue.
    goal = question.split("==== INITIAL TASK INPUTS", 1)[0].split(
        "==== AVAILABLE EVIDENCE SOURCES", 1)[0]
    rationale = action["reasoning"]
    # The verified answer can identify a public supporting value, but it
    # cannot create a claim: only the independent anchors are considered.
    answer = action["params"].get("answer", "") if action["action"] == "complete" else ""
    decision_text = rationale + "\n" + str(answer) + "\n" + "\n".join(
        task["task_instruction"] for task in action["params"].get("tasks", []))
    result = set()
    for cid, item in anchored.items():
        claim = item["claim"]
        owner, field = item["task_id"], claim["attribute"]
        value, subject = claim["value"], claim["subject"]
        if field in required.get(owner, set()):
            result.add(cid)
        elif any(type(v) is type(value) and v == value for v in cells[(owner, field)]):
            result.add(cid)
        elif mentions_field(goal, field) or (
            _mentions(decision_text, subject) and (
                mentions_field(decision_text, field) or
                (isinstance(value, str) and _mentions(decision_text, value)) or
                field == "identifier_present")):
            result.add(cid)
        elif isinstance(value, str) and len(value) >= 4 and _mentions(decision_text, value):
            result.add(cid)
    return result


def _dispatch_focus(selected):
    """Group fields by operation and source scope, not by field alone."""
    groups = {}
    for i, opt in enumerate(selected, 1):
        key = (opt["operation"], tuple(sorted(opt["source_ids"])))
        fields, dispatches = groups.setdefault(key, ([], []))
        fields.extend(f for f in opt["target_fields"] if f not in fields)
        dispatches.append(i)
    return groups


def _compact_record_claims(candidates, public):
    """Group repeated public record values without losing row identity.

    This is an observation summary, not a completeness or truth assertion.
    Scope stays in the original claim and relation ledger. For rendering
    only, group different row scopes in one report and preserve the public
    record-index-to-value mapping; never infer equality across records.
    """
    from collections import defaultdict
    buckets = defaultdict(list)
    for cid, item in candidates:
        claim = item["claim"]
        index = claim.get("record_index")
        scope = claim.get("valid_scope")
        if (claim["surface"] != "result" or type(index) is not int or index < 1
                or claim["attribute"] == "identifier_present"
                or not isinstance(scope, str) or not scope or scope == "same_record"):
            continue
        # The parser deliberately gives separate observations different
        # valid_scope values. Including the scope in this display key
        # prevented real multi-row reports from ever being compacted.
        key = (_report_key(item["report"]), item["task_id"], claim["subject"],
               claim["attribute"], claim.get("source_id"))
        if not all(v is None or isinstance(v, (str, tuple)) for v in key):
            continue
        buckets[key].append((cid, item))
    summaries, consumed = [], set()
    for (_, _, subject, field, _), entries in buckets.items():
        if len(entries) < 3:
            continue
        by_value, indices = {}, set()
        for cid, item in entries:
            claim = item["claim"]
            index = claim["record_index"]
            if index in indices:
                break
            indices.add(index)
            by_value.setdefault(_literal(claim["value"]), []).append(index)
        else:
            groups = "; ".join(value + (" in record " if len(ids) == 1 else " in records ")
                               + ", ".join(map(str, sorted(ids))) for value, ids in by_value.items())
            line = (f"- {_report_name(entries[0][1]['report'])} result reports "
                    f"{subject} / {field}: {groups}.")
            original = sum(len(_claim_line(item)) for _, item in entries)
            if len(line) < original and _safe(line, public):
                summaries.append(line)
                consumed.update(cid for cid, _ in entries)
    return summaries, consumed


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
    # Preserve the existing admission gate: the unchanged Action reasoning
    # is still part of the SFT target even when Thinking can be replayed.
    if not _safe(action["reasoning"], public):
        return {**rejected("unsafe_existing_assessment"),
                "unobserved_identifiers": unknown_public_identifiers(action["reasoning"], public)}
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

    context = state.get("decision_context")
    if context is not None:
        if context.get("completion") != state.get("goal_assessment"):
            return rejected("decision_context_completion_mismatch")
        if bool(context.get("completion")) != state.get("can_complete"):
            return rejected("decision_context_action_mismatch")
    anchored = anchor_claims(snapshot, reports, rnd)
    relevant_ids = {opt["task_id"] for opt in selected}
    relevant_ids.update(parent for opt in selected for parent in opt.get("required_parent_fields", {}))
    repairing = {opt["task_id"] for opt in selected if opt["operation"] in REPAIR}
    # Preserve explicit disagreements and all bound impact proofs. Positive
    # relations need a decision-relevant endpoint; unrelated history is not
    # emitted merely to fill a quota.
    focused_ids = _relevant_claim_ids(
        anchored, selected, action, question, state.get("goal_assessment") or {})
    groups = evidence_relations(snapshot, anchored, relevant_ids, selected, public)
    for kind in ("agreement", "shared_source", "dependency"):
        groups[kind] = [item for item in groups[kind]
                        if any(cid in focused_ids for cid in item[1])]
    relations = [item for group in groups.values() for item in group]
    joints = joint_witnesses(selected, tasks, scene, reports, anchored, public)
    repair_joints = joint_repair_witnesses(selected, tasks, scene, reports, anchored,
                                          action["reasoning"], public)
    _, progress = progress_lines(question, reports, anchored, selected, tasks, groups, public)
    used = {cid for _, pair in groups["conflict"] + groups["agreement"] for cid in pair}
    candidates = [(cid, item) for cid, item in anchored.items()
                  if cid not in used and cid in focused_ids]
    # Avoid unrelated long candidate lists. Prefer fields that the selected
    # task needs, or claims explicitly mentioned by the reviewed assessment.
    fields = {field for opt in selected for field in opt["target_fields"]}
    fields.update(field for opt in selected for fs in opt.get("required_parent_fields", {}).values() for field in fs)
    candidates.sort(key=lambda pair: (
        0 if pair[1]["task_id"] in relevant_ids else 1,
        0 if pair[1]["claim"]["attribute"] in fields else 1,
        0 if _mentions(action["reasoning"], pair[1]["claim"]["subject"]) else 1,
        _order(pair[1]), pair[0]))
    completion_proof = state.get("goal_assessment") or {}
    replay_diagnostics = {}
    aggregate = (completion_operation_evidence(completion_proof, action, reports, public,
                                               scene=scene, anchored=anchored,
                                               diagnostics=replay_diagnostics)
                 if action["action"] == "complete" else None)
    aggregate_lines, aggregate_slots = aggregate or ([], set())
    compact, compact_ids = (_compact_record_claims(candidates, public)
                            if repairing else ([], set()))
    claims, emitted_ids, aggregated_ids = list(compact), set(compact_ids), set()
    for cid, item in candidates:
        if cid in compact_ids:
            continue
        if _report_key(item["report"]) in aggregate_slots:
            aggregated_ids.add(cid)
            continue
        line = _claim_line(item)
        if len(line) <= 300 and _safe(line, public) and line not in claims:
            claims.append(line)
            emitted_ids.add(cid)
    # Do not discard required operands just because six earlier claims fit.
    covered = {_report_key(anchored[cid]["report"]) for cid in used | emitted_ids} | aggregate_slots
    historical_links, historical_joints = historical_witnesses(reports, public)
    # Literal fallback is only for reports connected to a current dispatch
    # or an explicitly referenced result. Never pad with arbitrary excerpts.
    relevant_slots = {_report_key(item["report"]) for cid, item in anchored.items()
                      if cid in focused_ids or item["task_id"] in relevant_ids}
    direct = direct_result_evidence(
        reports, public, action["reasoning"] + "\n" + "\n".join(
            task["task_instruction"] for task in tasks), covered,
        [task["context"] for task in tasks], relevant_slots=relevant_slots,
        required_fields=fields)
    goals = output_goal_lines(question, scene, selected, not selected, public)

    # Bind impact proofs before rendering, regardless of source partition.
    # The proof must agree with the actual received evidence and current
    # selected action; it is not a label-conditioned post-processing pass.
    impact_proofs = state.get("goal_impact") or []
    rendered_impacts = [render_impact(p, reports, selected, tasks, action, public,
                              scene=scene, anchored=anchored,
                              completion_proof=state.get("goal_assessment")) for p in impact_proofs]
    if any(x is None for x in rendered_impacts):
        return rejected("nonblocking_witness_not_publicly_bound")
    impact_evidence = [e for e, _, _ in rendered_impacts]
    nonblocking = [line for _, lines, _ in rendered_impacts for line in lines]
    nonblocking_locations = {loc for _, _, locations in rendered_impacts for loc in locations}
    if completion_proof.get("basis") == "public_goal_hypothesis_invariance":
        invariant = render_invariant_completion(completion_proof, reports, public,
                                                scene=scene, anchored=anchored)
        if invariant is None:
            return rejected("completion_hypotheses_not_publicly_bound")
        evidence, explanation, locations = invariant
        impact_evidence.extend(evidence)
        nonblocking.extend(explanation)
        nonblocking_locations.update(locations)
    if completion_proof.get('scoped_omissions'):
        omission = render_scoped_omissions(completion_proof, reports, public,
                                           scene=scene, anchored=anchored)
        if omission is None:
            return rejected('completion_omission_support_not_publicly_bound')
        evidence, explanation, locations = omission
        impact_evidence.extend(evidence)
        nonblocking.extend(explanation)
        nonblocking_locations.update(locations)
    if completion_proof.get('alternative_support'):
        alternate = render_alternative_support(completion_proof, reports, public, scene=scene, anchored=anchored)
        if alternate is None:
            return rejected('completion_alternative_not_publicly_bound')
        evidence, explanation, locations = alternate
        impact_evidence.extend(evidence)
        nonblocking.extend(explanation)
        nonblocking_locations.update(locations)
    recovery_impacts = []
    effect = ((context or {}).get('diagnostics') or {}).get('counterfactual_assessment') or {}
    if selected and effect.get('outcome') in {'output_sensitive', 'constraint_sensitive'}:
        sensitivity = render_sensitive_effect(effect, reports, public, scene=scene, anchored=anchored)
        if sensitivity is None:
            return rejected('recovery_counterfactual_not_publicly_bound')
        evidence, explanation = sensitivity
        impact_evidence.extend(evidence)
        recovery_impacts.extend(explanation)
    # Keep semantic groups separate until rendering. Only the initial
    # state has no reports; do not add a generic assessment to every turn.
    evidence = ([] if rnd == 1 else
                [*claims, *(line for line, _ in direct),
                 *(line for line, _ in relations), *joints, *repair_joints,
                 *historical_joints, *historical_links])
    evidence.extend(impact_evidence)
    evidence.extend(aggregate_lines)
    # Keep only specific input dependencies/status problems from the old
    # report status projection. Do not repeat generic ready/remaining prose.
    concrete_progress = [line for line in progress if
                         " requires " in line or "partial delivery" in line
                         or "reported status" in line or "conflicting reported values" in line]
    concrete_progress = [line for line in concrete_progress if not any(
        line == f"- {loc}: conflicting reported values; reconcile before relying on them."
        for loc in nonblocking_locations)]
    impacts = dependency_impact_lines(selected, reports, anchored, state, public)
    goal_effects = [*nonblocking, *recovery_impacts, *impacts]
    decision = []
    for (operation, sources), (focus_fields, dispatches) in _dispatch_focus(selected if rnd > 1 else []).items():
        # The same field from different sources is not the same dispatch.
        # Retain source scope unless already explicit in the reviewed rationale.
        if (all(mentions_field(action["reasoning"], f) for f in focus_fields)
                and all(_mentions(action["reasoning"], sid) for sid in sources)):
            continue
        target = ", ".join(focus_fields)
        scope = " using " + ", ".join(sources) if sources else ""
        # Grouping is a display summary only; keep dispatch identity if
        # multiple same-source tasks may have different subject scopes.
        suffix = (" (dispatches " + ", ".join(map(str, dispatches)) + ")"
                  if len(dispatches) > 1 else "")
        decision.append(OPERATION[operation] + " for " + target + scope + suffix + ".")
    # Reviewed reasoning may contain the only public explanation of goal
    # sufficiency or a complex constraint. Do not drop it by fuzzy matching.
    # A verified operator replay replaces the original completion rationale,
    # including unverified intermediate arithmetic and clipped evidence quotes.
    # Otherwise preserve the existing explanation; audit the fallback explicitly.
    rationale = "" if aggregate else action["reasoning"].strip()
    repair_needs = []
    if selected:
        for i, (opt, task) in enumerate(zip(selected, tasks), 1):
            operation = opt["operation"]
            focus = list(opt["target_fields"])
            source = list(opt["source_ids"])
            if (not all(mentions_field(task["task_instruction"], field) for field in focus)
                    or not all(_mentions(task["task_instruction"], sid) for sid in source)):
                return rejected("dispatch_scope_not_bound")
            # No repeated tool list or full task instruction.
            required = sorted({f for fs in opt.get("required_parent_fields", {}).values() for f in fs
                               if _mentions(task["context"], f) or _mentions(task["task_instruction"], f)})
            if required and not any(
                    f"Dispatch {i} requires " in line for line in concrete_progress[:5]):
                decision.append(f"Dispatch {i} input dependencies: " + ", ".join(required) + ".")
            if operation in REPAIR:
                marker = " Current evidence need: "
                need = task["context"].rsplit(marker, 1)[1].strip() if marker in task["context"] else ""
                if need and len(need) <= 650 and _safe(need, public) and need not in repair_needs:
                    repair_needs.append(need)
        if repair_needs:
            # Retain explicit verification scope, but don't repeat an
            # identical justification already in the reviewed rationale.
            decision.extend(n for n in repair_needs
                         if n.casefold() not in action["reasoning"].casefold())
        if len(selected) > 1 and (rnd > 1 or "parallel" not in rationale.casefold()):
            decision.append("Dispatch the selected independent tasks in parallel.")
        if repairing:
            decision.append("Defer work that requires the unresolved findings until usable evidence returns.")
    # Planning starts from the goal; subsequent turns start from what was
    # observed. Concrete goal effects precede execution.
    if rnd == 1:
        groups_to_render = (goals, evidence, [rationale, *decision])
    else:
        groups_to_render = (evidence, [*goals, *concrete_progress[:5], *goal_effects],
                            [rationale, *decision])
    thinking, duplicates = _render_reasoning(*groups_to_render)
    if not thinking or not _safe(thinking, public):
        return rejected("unsafe_structured_analysis")
    projection = {}
    if aggregate:
        projection["action_reasoning_target"] = (
            "The received operands support all requested outputs; further retrieval is unnecessary."
            if not nonblocking else
            "The received evidence supports completion without resolving the remaining nonblocking discrepancies.")
    return {**base, "status": "constructed", "thinking": thinking, **projection,
            "diagnostics": {
                "public_reports": len(reports), "anchored_claims": len(anchored),
                "emitted_claims": len(claims), "emitted_conflict_pairs": len(groups["conflict"]),
                "emitted_agreement_pairs": len(groups["agreement"]),
                "emitted_shared_source_pairs": len(groups["shared_source"]),
                "emitted_dependency_links": len(groups["dependency"]),
                "emitted_joint_witnesses": len(joints),
                "emitted_joint_repair_witnesses": len(repair_joints),
                "task_requirements": bool(goals), "progress_statements": len(concrete_progress) + len(impacts) + 1,
                "dependency_impact_statements": len(impacts),
                "nonblocking_impact_statements": len(nonblocking),
                "recovery_effect_statements": len(recovery_impacts),
                **{"impact_proof_" + basis: sum(p["basis"] == basis for p in impact_proofs)
                   for basis in sorted({p["basis"] for p in impact_proofs})},
                "duplicate_lines_removed": duplicates,
                "rendering": "state_adaptive_prose",
                "emitted_direct_results": len(direct),
                "emitted_literal_results": sum(kind == "literal_result" for _, kind in direct),
                "emitted_historical_links": len(historical_links),
                "emitted_historical_joints": len(historical_joints),
                "global_claim_candidates": len(anchored) - len(used),
                "decision_relevant_claims": len(focused_ids),
                "unselected_claims": len(set(anchored) - focused_ids - used),
                "thinking_characters": len(thinking),
                "operator_completion_replayed": bool(aggregate),
                "operator_completion_fallback": action["action"] == "complete" and not aggregate,
                "aggregated_claims": len(aggregated_ids),
                "operator_reasoning_units": len(aggregate_lines),
                "recovery_compacted_claims": len(compact_ids),
                "recovery_compact_units": len(compact),
                "recovery_compacted_decisions": bool(compact_ids),
                "recovery_indexed_result_candidates": sum(
                    item["claim"]["surface"] == "result"
                    and type(item["claim"].get("record_index")) is int
                    and item["claim"]["record_index"] > 0
                    and item["claim"]["attribute"] != "identifier_present"
                    for _, item in candidates) if repairing else 0,
                "emitted_atomic_claims": len(emitted_ids),
                "completion_replay_status": replay_diagnostics.get("status", "not_applicable"),
                "global_claims_emitted": sum(anchored[cid]["task_id"] not in relevant_ids for cid in emitted_ids),
                "repair_focus_statements": len(repair_needs),
                "dispatch_width": len(selected), "mixed_repair_progress": bool(
                    repairing and any(opt["operation"] not in REPAIR for opt in selected)),
                "assessment_source": ("public_operator_replay" if aggregate
                                      else "existing_reviewed_action_reasoning"),
            }}
