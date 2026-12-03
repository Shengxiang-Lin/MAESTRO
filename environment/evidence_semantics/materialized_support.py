"""Reuse an actual complete delivery of the same immutable query contract.

This supplies a logical operand, never a synthetic delivery or a truth choice
between conflicting reports. No source row or unpublished WorkProduct is read.
"""
from copy import deepcopy
import hashlib
import json
from environment.evidence_intervention.inspection.public_goal import parse_goal_rows
from environment.evidence_intervention.inspection.claim_comparison import public_report_conflicts
from environment.evidence_intervention.reporting.surface import delivered_records, COMPLETE_ROW_PARTIAL_FIELDS


def query_signature(task):
    if not task.get('source_ids') or not task.get('operator_chain'): return None
    names = {node: 'external_'+str(i) for i, node in enumerate(task.get('external_inputs', []))}
    chain = []
    for i, step in enumerate(task.get('operator_chain', [])):
        item = {k: deepcopy(v) for k, v in step.items() if k not in {'id', 'inputs'}}
        item['inputs'] = [names.get(node, node) for node in step.get('inputs', [])]
        chain.append(item); names[step['id']] = 'step_'+str(i)
    contract = {'sources': sorted(task['source_ids']), 'parents': task.get('depends_on', []),
                'input_schema': task.get('input_schema', {}), 'chain': chain,
                'fields': task['outputs']['typed_relation'],
                'output': names.get(task.get('program_node_id'), task.get('program_node_id'))}
    return hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()


def resolve_public_operands(scene, reports):
    tasks = {task['task_id']: task for task in scene['macro_graph']['tasks']}
    terminal = tasks.get(scene['macro_graph']['terminal_task_id'])
    if terminal is None: return dict(reports), {}, []
    result, bindings, proofs = dict(reports), {}, []
    for owner in terminal.get('depends_on', []):
        finish = (reports.get(owner) or {}).get('finish_result') or {}
        if finish.get('status') == 'done': continue
        if finish and (finish.get('status') != 'partial'
                       or COMPLETE_ROW_PARTIAL_FIELDS not in (finish.get('summary') or '')): continue
        signature = query_signature(tasks[owner])
        if signature is None: continue
        fields = tasks[owner]['outputs']['typed_relation']
        candidates = []
        for provider, report in sorted(reports.items()):
            if provider == owner or provider not in tasks or query_signature(tasks[provider]) != signature: continue
            if public_report_conflicts(report): continue
            rows = parse_goal_rows(report, fields)
            if rows is None: continue
            # A partial own delivery must agree on every retained value.
            partial = delivered_records(finish.get('result')) if finish else None
            if finish:
                if partial is None: continue
                from .support_trace import validates_frozen_support
                required = [[owner, i, f] for i, old in enumerate(partial)
                            for f, value in old['values'].items() if value is not None]
                if not validates_frozen_support({owner: [old['values'] for old in partial]},
                        {owner: rows}, {'required_cells': required}): continue
            candidates.append((provider, report, rows))
        if not candidates: continue
        bag = lambda rows: sorted(json.dumps(row, sort_keys=True) for row in rows)
        if any(bag(rows) != bag(candidates[0][2]) for _, _, rows in candidates[1:]): continue
        provider, report, _ = candidates[0]
        result[owner] = report; bindings[owner] = provider
        proofs.append({'task_id': owner, 'provider_task_id': provider, 'query_signature': signature})
    return result, bindings, proofs


def completion_reports(proof, reports):
    bindings = proof.get('public_operand_bindings', {})
    return {owner: reports[bindings.get(owner, owner)] for owner in proof['supporting_task_ids']}
