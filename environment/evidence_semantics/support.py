"""Goal support from received operands; private admission is a separate veto."""
import json
from environment.task_construction.execution.program_ir import Relation, ProgramError, _apply
from . import public_records
from .policy import (POLICY, SEMANTICS_VERSION, required_delivery_owners,
                     permits_local_completion, terminal_specialist_tools)

_SIMPLE = {"arithmetic", "compare_select", "verify"}


def replay_public_goal(scene, reports):
    """Public replay with a private negative-only admission check."""
    return replay_goal_operands(scene, reports, validate_frozen=True)


def replay_goal_operands(scene, reports, *, validate_frozen, policy=None, allow_ambiguous=False):
    """Public calculation; the witness path never reads frozen rows or Gold."""
    def reject(reason, **details):
        return {"status": reason, "completion_supported": False, **details}
    try:
        graph = scene["macro_graph"]
        tasks = {t["task_id"]:t for t in graph["tasks"]}
        tid = graph["terminal_task_id"]
        terminal = tasks[tid]
        if terminal["source_ids"]:
            return reject("requires_source")
        spec = scene["problem_spec"]["macro_plan"].get("goal_spec")
        if not spec:
            return reject("unsupported_goal_contract")
        chain = terminal["operator_chain"]
        from environment.evidence_semantics.policy import POLICY, PUBLIC_OPERATORS
        policy = policy or POLICY
        if len(chain) > policy.max_operators:
            return reject("operator_budget_exceeded")
        parents = terminal["depends_on"]
        external = terminal["external_inputs"]
        if (not chain or chain[-1]["op"] != "goal_format" or
                any(s["op"] not in PUBLIC_OPERATORS for s in chain) or
                not parents or len(parents) != len(set(parents)) or
                len(parents) != len(external) or len(set(external)) != len(external)):
            return reject("unsupported_terminal_chain")
        operations = {o["output"]:o for o in spec["operations"]}
        fmt = chain[-1]
        out_spec = spec["output_spec"]
        aliases = {o["output"]:o["source_field"] for o in spec["operations"] if o["op"] == "source_value"}
        aliases.update({o["output"]:"entity_final" for o in spec["operations"] if o["op"] == "lookup" and o.get("source") == "relation_chain"})
        if (fmt["output_kind"] != out_spec["kind"] or fmt["field_types"] != out_spec["fields"]
                or fmt["bindings"] != {k:aliases.get(v,v) for k,v in out_spec["bindings"].items()}):
            return reject("goal_format_contract_mismatch")
        kinds = []
        for step in chain:
            if step["op"] == "goal_compute":
                op = step["goal_operation"]
                if operations.get(step["output_field"]) != op:
                    return reject("goal_operation_contract_mismatch")
                # The current frozen compiler binds the first and second
                # source operands to their original roles, never sorted values.
                kind = op["op"]
                expected = (["coords_a","coords_b"] if kind == "geographic_distance"
                            else ["date_a","date_b"] if kind.startswith("temporal_")
                            else ["metric_a","metric_b"])
                if kind == "verify" and len(op["inputs"]) == 3:
                    expected = [op["inputs"][0], *expected]
                if step["input_fields"] != expected:
                    return reject("goal_operand_order_mismatch")
                kinds.append(kind)
        products, operands = {}, {}
        for i,(pid,node) in enumerate(zip(parents,external)):
            fields = tasks[pid]["outputs"]["typed_relation"]
            if tasks[pid]["program_node_id"] != node or terminal["input_schema"].get("input_"+str(i)) != fields:
                return reject("parent_binding_mismatch",parent=pid)
            rows = public_records.parse_goal_rows(reports.get(pid),fields, allow_ambiguous=allow_ambiguous)
            if rows is None:
                return reject("public_parent_parse_failed",parent=pid,fields=fields)
            if len(rows) > policy.max_input_rows:
                return reject("input_row_budget_exceeded", parent=pid)
            operands[pid] = rows
            products[node] = Relation(tuple(fields),tuple({"values":r,"support":(pid,)} for r in rows))
        for step in chain:
            inputs = [products[k] for k in step["inputs"]]
            if step["op"] == "goal_compute" and (len(inputs)!=1 or len(inputs[0].rows)!=1):
                return reject("ambiguous_goal_binding")
            if step["op"] == "group_count":
                vals = [r["values"] for r in inputs[0].rows]
                if not vals or any("observation_id" not in r for r in vals) or len({r["observation_id"] for r in vals}) != len(vals):
                    return reject("unproven_distinct_observation_count")
            if step["op"] == "join" and len(inputs[0].rows) * len(inputs[1].rows) > policy.max_intermediate_rows:
                return reject("join_work_budget_exceeded")
            products[step["id"]] = _apply(step,inputs)
            if len(products[step["id"]].rows) > policy.max_intermediate_rows:
                return reject("intermediate_row_budget_exceeded")
        result = products[terminal["program_node_id"]]
        if list(result.columns) != terminal["outputs"]["typed_relation"] or len(result.rows)!=1:
            return reject("ambiguous_goal_output")
        if set(result.rows[0]["support"]) != set(parents):
            return reject("incomplete_public_support")
        rows = [r["values"] for r in result.rows]
        # Private checks occur only AFTER public parsing and execution.
        # Full input-set equality deliberately rejects missing, reordered
        # value bindings, and wrong-but-answer-preserving operands.
        if validate_frozen:
            frozen = {r["task_id"]:[v["values"] for v in r["workproduct"]] for r in scene["task_feedback"]}
            for pid, actual in operands.items():
                if public_records._bag(actual) != public_records._bag(frozen[pid]):
                    return reject("public_parent_validation_failed",parent=pid)
            if public_records._bag(rows) != public_records._bag(scene["gold_answer"]):
                return reject("independent_answer_validation_failed")
        simple = bool(kinds) and set(kinds) <= _SIMPLE and not any(s["op"] in {"group_count","filter_gte","filter_eq"} for s in chain)
        return {"status":"satisfied","completion_supported":True,"terminal_task_id":tid,
                "supporting_task_ids":parents,"public_operands":operands,"expected":rows,
                "relation":"+".join(dict.fromkeys(kinds)) or "projection",
                "main_local_recommended":simple}
    except (ProgramError, KeyError, TypeError, ValueError, IndexError, ZeroDivisionError, OverflowError):
        return reject("invalid_or_unreplayable_goal_contract")


def ancestor_tasks(tasks, terminal):
    result, pending = set(), list(tasks[terminal].get('depends_on', []))
    while pending:
        tid = pending.pop()
        if tid in result:
            continue
        if tid not in tasks:
            raise ValueError('unknown_goal_dependency')
        result.add(tid)
        pending.extend(tasks[tid].get('depends_on', []))
    return result


def required_process_tasks(scene):
    """Resolve mandatory delivery owners; reject unknown process semantics."""
    return required_delivery_owners(
        scene.get("problem_spec", {}).get("macro_plan", {}),
        (task["task_id"] for task in scene["macro_graph"]["tasks"]),
    )


def process_deliveries_satisfied(state, required):
    """A derivable value is not a substitute for a mandatory real delivery."""
    return required is not None and all(
        state.public_status(owner) == "done"
        and not state.visible_discrepancy(owner)
        and state.usable(owner, required=set(state.tasks[owner]["outputs"]["typed_relation"]))
        for owner in required
    )


def solve_public_goal(scene, reports, *, policy=POLICY):
    """Public proof, without consulting task_feedback or gold_answer."""
    from .support_trace import resolve_public_operands
    resolved, bindings, alternatives = resolve_public_operands(scene, reports)
    proof = replay_goal_operands(scene, resolved, validate_frozen=False, policy=policy, allow_ambiguous=True)
    if proof.get('completion_supported') and bindings:
        proof['public_operand_bindings'] = bindings
        proof['alternative_support'] = alternatives
    if proof.get('completion_supported'):
        from .support_trace import trace_support
        try:
            proof['support_certificate'] = trace_support(scene, proof['public_operands'], proof['expected'], max_rows=policy.max_intermediate_rows)
        except (KeyError, TypeError, ValueError, IndexError):
            return {'status': 'unsupported_public_support_trace', 'completion_supported': False,
                    'semantics_version': SEMANTICS_VERSION, 'capability_policy': policy.as_dict()}
    return {**proof, 'semantics_version': SEMANTICS_VERSION,
            'capability_policy': policy.as_dict()}

def validate_public_goal(scene, proof):
    """Private veto AFTER derivation; never supplies operands or an answer."""
    if not proof.get('completion_supported'):
        return False
    frozen = {r['task_id']: [v['values'] for v in r['workproduct']]
              for r in scene.get('task_feedback', [])}
    def bag(rows):
        from collections import Counter
        return Counter(json.dumps(r, sort_keys=True, allow_nan=False) for r in rows)
    try:
        hypotheses = proof.get('public_hypothesis_operands', [proof['public_operands']])
        from .support_trace import trace_support, validates_frozen_support
        if proof.get('support_certificate') and trace_support(
                scene, proof['public_operands'], proof['expected']) != proof['support_certificate']:
            return False
        def supports(operands):
            if not proof.get('support_certificate'):
                return all(pid in frozen and bag(rows) == bag(frozen[pid]) for pid, rows in operands.items())
            certificate = trace_support(scene, operands, proof['expected'])
            return validates_frozen_support(operands, frozen, certificate)
        return (any(supports(operands) for operands in hypotheses)
                and bag(proof['expected']) == bag(scene['gold_answer']))
    except (KeyError, TypeError, ValueError):
        return False

def answer_text(rows) -> str:
    if len(rows) == 1 and len(rows[0]) == 1:
        field, value = next(iter(rows[0].items()))
        if field == "completion_rate_percent":
            return str(value) + "%"
        return str(value)
    return json.dumps(rows, ensure_ascii=False, separators=(",", ":"))

def terminal_rows(scene, report):
    from environment.evidence_semantics.public_records import (
        joint_result_rows, public_rows, _subject_name, structured_binding_fields,
    )
    graph = scene['macro_graph']
    task = next(t for t in graph['tasks'] if t['task_id'] == graph['terminal_task_id'])
    fields = task['outputs']['typed_relation']
    # Closed typed Result rows also represent structured answers. The
    # narrow natural-language structured parser remains an alternative.
    rows = public_rows(report, fields) or joint_result_rows(
        report, fields, structured_binding_fields(task))
    if rows is not None:
        return rows
    # A source-bound lookup can deliver a bare proper name instead of JSON.
    # Accept only the entire literal for a singleton entity goal, never
    # private rows, arbitrary narrative, or a name as a number.
    goal = scene.get("problem_spec", {}).get("macro_plan", {}).get("goal_spec") or {}
    output = goal.get("output_spec") or {}
    finish = (report or {}).get("finish_result") or {}
    text = finish.get("result")
    if (fields == ["answer"] and output.get("kind") == "single_entity"
            and output.get("fields") == {"answer": "str"}
            and output.get("bindings") == {"answer": "entity"}
            and any(step.get("op") == "lookup_by_key" for step in task.get("operator_chain", []))
            and finish.get("status") == "done" and isinstance(text, str)):
        name = text.strip().removesuffix(".")
        if _subject_name(name):
            return [{"answer": name}]
    return None

def terminal_witness(scene, task_id, reports):
    """A terminal mismatch witnessed by actual public operands, never Gold."""
    if (not scene.get('problem_spec', {}).get('macro_plan', {}).get('goal_spec')
            or task_id != scene['macro_graph']['terminal_task_id']):
        return None
    report = reports.get(task_id) or {}
    if (report.get('finish_result') or {}).get('status') != 'done':
        return None
    proof = solve_public_goal(scene, reports)
    if not proof.get('completion_supported'):
        return None
    returned = terminal_rows(scene, report)
    if not returned or returned == proof['expected']:
        return None
    return {'relation': proof['relation'], 'field': 'answer',
            'expected': proof['expected'], 'returned': returned,
            'operands': proof['public_operands'], 'calculation_operands': [],
            'parent_task_ids': proof['supporting_task_ids'],
            'evidence': 'The returned final result ' + json.dumps(returned, ensure_ascii=False)
                        + ' disagrees with the requested derivation from earlier returned operands: '
                        + json.dumps(proof['expected'], ensure_ascii=False) + '.',
            'issue_type': 'II3', 'public_goal_support': True}

def assess_typed_completion(state, scheduling, *, diagnostics=None, policy=POLICY):
    """Goal support may coexist with failed delivery; all critical disputes block."""
    def reject(reason, **details):
        if diagnostics is not None:
            diagnostics['goal_support_status'] = reason
            diagnostics.update(details)
        return None
    scene = state.scene
    goal = scene.get('problem_spec', {}).get('macro_plan', {}).get('goal_spec')
    if not isinstance(goal, dict) or not goal:
        return reject('typed_goal_required')
    tasks, reports = state.tasks, state.public_reports
    tid = scene['macro_graph']['terminal_task_id']
    proof = solve_public_goal(scene, reports, policy=policy)
    specialist = terminal_specialist_tools(scene)
    local = proof.get("completion_supported") and permits_local_completion(scene, policy=policy)
    if not local and state.public_status(tid) != "done":
        if specialist:
            return reject("specialist_delivery_required", blocking_task=tid,
                          required_specialist_tools=list(specialist))
        return reject(proof["status"] if not proof.get("completion_supported")
                      else "local_derivation_disabled")
    required_process = required_process_tasks(scene)
    if required_process is None:
        return reject('unsupported_process_obligation')
    if not process_deliveries_satisfied(state, required_process):
        return reject('unmet_process_obligation')
    if state.active_public_conflicts():
        return reject('unresolved_public_conflict')
    from environment.evidence_intervention.inspection.goal_assessment import nonblocking_report_impact
    from .support_trace import scoped_omissions
    omissions = scoped_omissions(proof, reports) if local else []
    omission_owners = {item['task_id'] for item in omissions}
    alternatives = proof.get('alternative_support', []) if local else []
    alternative_owners = {item['task_id'] for item in alternatives}
    for item in alternatives:
        provider = item['provider_task_id']
        if not state.usable(provider, required=set(tasks[provider]['outputs']['typed_relation'])):
            return reject('unusable_alternative_support', blocking_task=provider)
    current_issues = state.observable_issues()
    # The certificate must cover every issue for this owner, not merely one gap.
    omission_owners = {owner for owner in omission_owners if all(
        i.get('kind') in {'partial_delivery', 'done_but_incomplete'}
        for i in current_issues if i.get('task_id') == owner)}
    omissions = [item for item in omissions if item['task_id'] in omission_owners]
    needed = ancestor_tasks(tasks, tid)
    for parent in sorted(needed):
        if parent not in reports:
            return reject('missing_required_delivery', blocking_task=parent)
        gap = state.visible_discrepancy(parent)
        exception = nonblocking_report_impact(state, parent) if gap else None
        if parent in alternative_owners:
            continue
        if parent in omission_owners and state.public_status(parent) in {'done', 'partial'}:
            continue
        if gap and exception is None:
            return reject('unresolved_required_evidence', blocking_task=parent)
        required = set(tasks[parent]['outputs']['typed_relation'])
        if exception and exception.get('direct_consumers'):
            required = {f for c in exception['direct_consumers'] for f in c['required_fields']}
        if (state.public_status(parent) not in ({'done', 'partial'} if exception else {'done'})
                or not state.usable(parent, required=required)):
            return reject('unusable_required_evidence', blocking_task=parent)
    status = state.public_status(tid)
    missing = tid in reports and status == 'missing'
    bypass = sorted(({tid} if tid in scheduling.get('repair', []) else set()) | omission_owners | alternative_owners)
    issues = state.observable_issues()
    harmless = _observed_nonblocking_proofs(issues, state.nonblocking_public_conflicts())
    for issue in issues:
        owner = issue.get('task_id')
        if owner != tid and owner in needed and owner not in (omission_owners | alternative_owners) and not issue.get('goal_impact'):
            return reject('uncovered_required_anomaly', blocking_task=owner)
    route = "main_local"
    if not local:
        # Source-bound or unsupported computations can complete after an
        # actual, usable delivery. Never synthesize an execution or infer
        # the returned answer from the private WorkProduct.
        gap = state.visible_discrepancy(tid)
        if (bypass or (gap and not nonblocking_report_impact(state, tid))
                or not state.usable(tid, required=set(tasks[tid]["outputs"]["typed_relation"]))):
            return reject("unusable_delivered_terminal")
        rows = terminal_rows(scene, reports[tid])
        fields = set(tasks[tid]["outputs"]["typed_relation"])
        if (not rows or any(set(row) != fields or any(v is None for v in row.values())
                            for row in rows)):
            return reject("terminal_output_not_publicly_supported")
        if any(issue.get("task_id") == tid and not issue.get("goal_impact") for issue in issues):
            return reject("uncovered_required_anomaly", blocking_task=tid)
        # An independently replayable computation is a consistency witness,
        # not a substitute for the specialist's received result.
        if specialist and proof.get("completion_supported"):
            if rows != proof["expected"]:
                return reject("specialist_result_disagrees_with_public_operands", blocking_task=tid)
        proof = {"supporting_task_ids": [tid], "public_operands": {tid: rows},
                 "expected": rows, "relation": "delivered goal output"}
        route = "delivered_terminal"
    basis = ('public_terminal_rederivation' if tid in bypass else
             'public_terminal_nonblocking_context' if harmless else 'public_goal_support')
    result = {'status': 'satisfied', 'basis': basis,
              'semantics_version': SEMANTICS_VERSION, 'capability_policy': policy.as_dict(),
              'resolution_engine': 'public_goal_replay', 'completion_route': route,
              'completion_supported': True, 'terminal_task_id': tid,
              'supporting_task_ids': proof['supporting_task_ids'],
              'relation': proof['relation'], 'public_operands': proof['public_operands'],
              'expected': proof['expected'], 'derived_answer': answer_text(proof['expected']),
              'bypassed_repairs': bypass, 'nonblocking_proofs': harmless or [],
              'required_support_tasks': sorted(needed),
              'irrelevant_task_ids': sorted(set(tasks) - needed - {tid} - required_process),
              **({'support_certificate': proof['support_certificate']} if proof.get('support_certificate') else {}),
              **({'public_operand_bindings': proof['public_operand_bindings'], 'alternative_support': alternatives,
                  'impact_mechanisms': ['equivalent_public_delivery']} if alternatives else {}),
              **({'scoped_omissions': omissions, 'impact_mechanisms': ['unused_field']} if omissions else {}),
              **({'missing_terminal_delivery': True} if missing else {})}
    if diagnostics is not None:
        diagnostics['goal_support_status'] = 'supported'
        diagnostics['nonblocking_completion'] = 'public_goal_support'
    return result

def assess_invariant_completion(state, scheduling, *, diagnostics=None, policy=POLICY):
    """Bounded joint hypotheses for explicit, source-bound scalar Result/Summary claims.

    These are the explicit received alternatives, not an assertion that either
    reporter is true. Every unresolved required issue must be represented; all
    combinations are evaluated together. No private value selects a hypothesis.
    """
    tid = state.scene['macro_graph']['terminal_task_id']
    if (not permits_local_completion(state.scene, policy=policy) or tid in state.public_reports
            or state.active_public_conflicts()
            or not process_deliveries_satisfied(state, required_process_tasks(state.scene))):
        return None
    affected = set(scheduling.get('repair', []))
    terminal = state.tasks[tid]
    if (not affected or not affected <= set(terminal['depends_on'])
            or set(scheduling.get('ready', []) + scheduling.get('blocked', [])) - {tid}):
        return None
    issues = state.observable_issues()
    if {i.get('task_id') for i in issues} != affected or any(i.get('kind') != 'intra_report_conflict'
            or i.get('issue_type') != 'I2' or i.get('task_id') not in affected for i in issues):
        return None
    for parent in ancestor_tasks(state.tasks, tid) - affected:
        if (state.public_status(parent) != 'done' or state.visible_discrepancy(parent)
                or not state.usable(parent, required=set(state.tasks[parent]['outputs']['typed_relation']))):
            return None
    from .alternatives import analyze_alternatives
    result = analyze_alternatives(state.scene, state.public_reports, affected, policy=policy)
    if diagnostics is not None:
        diagnostics['counterfactual_assessment'] = {k: v for k, v in result.items() if k != 'proof'}
    proof = result.get('proof')
    if proof and diagnostics is not None:
        diagnostics.pop('blocking_task', None)
        diagnostics['goal_support_status'] = 'supported_by_joint_hypotheses'
        diagnostics['nonblocking_completion'] = 'public_goal_joint_hypothesis_invariance'
    return proof


def prove_public_invariance(scene, reports, affected, *, policy=POLICY):
    from .alternatives import analyze_alternatives
    return analyze_alternatives(scene, reports, affected, policy=policy).get('proof')


def completion_covers_witnesses(proof, issues, conflicts):
    """Bind an impact label to this proof's actual anomaly owners and fields."""
    if (proof.get('semantics_version') != SEMANTICS_VERSION
            or proof.get('completion_supported') is not True
            or not proof.get('public_operands') or not proof.get('expected')
            or set(proof.get('supporting_task_ids', [])) != set(proof['public_operands'])):
        return False
    harmless = proof.get('nonblocking_proofs', [])
    terminal = proof.get('terminal_task_id')
    hypothesis_fields = {(b['task_id'], b['field'])
                         for h in proof.get('hypotheses', []) for b in h['bindings']}
    for issue in issues:
        owner = issue.get('task_id')
        if (issue.get('kind') in {'missing_delivery', 'partial_delivery', 'done_but_incomplete'}
                and any(p['task_id'] == owner for p in proof.get('alternative_support', []))):
            continue
        if (issue.get('kind') in {'partial_delivery', 'done_but_incomplete'}
                and any(p['task_id'] == owner for p in proof.get('scoped_omissions', []))):
            continue
        if owner in proof.get('irrelevant_task_ids', []):
            continue
        if owner == terminal and owner in proof.get('bypassed_repairs', []):
            continue
        if ((owner, issue.get('changed_field')) in hypothesis_fields
                and issue.get('kind') == 'intra_report_conflict' and issue.get('issue_type') == 'I2'):
            continue
        if not bind_nonblocking_witnesses([issue], [], harmless):
            return False
    return not conflicts or bind_nonblocking_witnesses([], conflicts, harmless)


def assess_completion(state, scheduling, *, diagnostics=None):
    """Evaluate the current typed goal; unsupported contracts cannot complete."""
    details = diagnostics if diagnostics is not None else {}
    proof = assess_typed_completion(state, scheduling, diagnostics=details)
    if proof is not None:
        return proof
    reason = details.get("goal_support_status")
    proof = (assess_invariant_completion(state, scheduling, diagnostics=details)
             if reason in {"unresolved_required_evidence", "unusable_required_evidence",
                           "uncovered_required_anomaly"} else None)
    if proof is not None:
        if diagnostics is not None:
            diagnostics["nonblocking_completion"] = "public_goal_joint_hypothesis_invariance"
        return proof
    if diagnostics is not None:
        diagnostics["nonblocking_completion"] = "blocking_work_or_conflict"
        diagnostics["repair_count"] = len(scheduling.get("repair", []))
    return None


# Bind current public anomaly witnesses independently of intervention generation.
LOCAL_NONBLOCKING_BASES = frozenset({
    "public_disjoint_catalog_context", "public_prior_constraint_support",
    "public_complete_rows_unused_fields", "public_unused_display_claim_conflict",
    "public_unchanged_consumer_projection",
})
CROSS_NONBLOCKING_BASES = frozenset({
    "public_unused_cross_report_claim_conflict",
    "public_prior_constraint_invariant_conflict",
})


def bound_nonblocking_conflict(event, proofs):
    """Bind a nonblocking proof to the actual two endpoints and observed values.

    Shared by decision partitioning and terminal admission. A local proof,
    missing endpoint, or stale conflict value cannot release another event.
    """
    proof = event.get("goal_impact") or {}
    endpoints = [e.get("task_id") for e in proof.get("endpoints", [])]
    return bool(
        proof in proofs and proof.get("basis") in CROSS_NONBLOCKING_BASES
        and proof.get("decision_effect") == "invariance_allowed"
        and proof.get("impact_level") == "none"
        and event.get("comparison_kind", "same_claim") == "same_claim"
        and proof.get("claim") == event.get("claim")
        and proof.get("observed_values") == event.get("observed_values")
        and endpoints == event.get("compared_parent_tasks")
        and len(endpoints) == 2 and len(set(endpoints)) == 2
        and all(endpoints)
    )


def bind_nonblocking_witnesses(issues, conflicts, proofs):
    """Return the unique current proofs, or None on an uncovered witness.

    A proof object's presence in a reward snapshot is not sufficient:
    local witnesses must identify the same task and anomaly, and cross
    witnesses must bind an actual received disagreement. Generation,
    completion and decision partitioning share these admission semantics.
    Extra historical proofs cannot cover an unrelated current witness.
    """
    if not (issues or conflicts) or not proofs:
        return None
    if any(not isinstance(p, dict)
           or p.get("basis") not in LOCAL_NONBLOCKING_BASES | CROSS_NONBLOCKING_BASES
           or p.get("decision_effect") != "invariance_allowed"
           or p.get("impact_level") != "none" for p in proofs):
        return None
    bound = []
    def record(proof):
        if proof not in bound:
            bound.append(proof)
    for issue in issues:
        proof = issue.get("goal_impact")
        if not isinstance(proof, dict) or proof not in proofs:
            return None
        basis = proof["basis"]
        if basis in LOCAL_NONBLOCKING_BASES:
            if not proof.get("task_id") or proof["task_id"] != issue.get("task_id"):
                return None
            if basis in {"public_disjoint_catalog_context", "public_prior_constraint_support"}:
                if not proof.get("contextual_issue") or proof["contextual_issue"] != issue.get("contextual_issue"):
                    return None
            elif basis == "public_complete_rows_unused_fields":
                if issue.get("issue_type") != "I1" or not proof.get("missing_fields"):
                    return None
            elif basis == "public_unused_display_claim_conflict":
                if (issue.get("issue_type") != "I2" or not proof.get("disputed_field")
                        or proof["disputed_field"] != issue.get("changed_field")):
                    return None
            elif basis == "public_unchanged_consumer_projection":
                if (not proof.get("changed_field") or proof["changed_field"] != issue.get("changed_field")
                        or proof.get("issue_type") != issue.get("issue_type")):
                    return None
        else:
            if (issue.get("issue_type") != "II1"
                    or issue.get("task_id") not in {p.get("task_id") for p in proof.get("endpoints", [])}
                    or not any(bound_nonblocking_conflict(event, [proof]) for event in conflicts)):
                return None
        record(proof)
    for event in conflicts:
        if not bound_nonblocking_conflict(event, proofs):
            return None
        record(event["goal_impact"])
    return bound


def _observed_nonblocking_proofs(issues, conflicts):
    """One current-witness binding for completion and decision supervision."""
    return bind_nonblocking_witnesses(issues, conflicts,
        [i.get("goal_impact") for i in issues] + [e.get("goal_impact") for e in conflicts])
