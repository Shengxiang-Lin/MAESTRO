"""Goal support from received operands; private admission is a separate veto."""
import json
from .policy import (POLICY, SEMANTICS_VERSION, required_delivery_owners,
                     permits_local_completion, terminal_specialist_tools)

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
    from environment.evidence_intervention.inspection.public_goal import _replay_public_goal
    from .materialized_support import resolve_public_operands
    resolved, bindings, alternatives = resolve_public_operands(scene, reports)
    proof = _replay_public_goal(scene, resolved, validate_frozen=False, policy=policy, allow_ambiguous=True)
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

def answer_text(rows):
    from environment.trajectory_synthesis.main.trajectory_builder import _answer_text
    return _answer_text({'gold_answer': rows})

def terminal_rows(scene, report):
    from environment.evidence_intervention.inspection.joint_evidence import (
        joint_result_rows, structured_binding_fields, public_rows, _subject_name)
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
    if not scene.get('problem_spec', {}).get('macro_plan', {}).get('goal_spec'):
        return reject('legacy_goal_contract')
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
    from environment.evidence_intervention.inspection.goal_assessment import (
        nonblocking_report_impact, _observed_nonblocking_proofs)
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
    from environment.evidence_intervention.inspection.goal_assessment import bind_nonblocking_witnesses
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
    """Evaluate a typed goal; isolate old contracts in their historical adapter."""
    if state.scene.get("problem_spec", {}).get("macro_plan", {}).get("goal_spec"):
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
    from environment.evidence_intervention.inspection.historical_completion import assess_historical_completion
    return assess_historical_completion(state, scheduling, diagnostics=diagnostics)
