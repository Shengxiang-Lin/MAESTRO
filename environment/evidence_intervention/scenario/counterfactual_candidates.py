"""Rank existing executable report variants by independently replayed effects.

Private source rows only enumerate legal existing fault primitives. Impact is
computed from the resulting public report and is a search hint, never a label.
"""
from collections import defaultdict, deque
from types import SimpleNamespace
import hashlib
import json
from environment.evidence_semantics.alternatives import analyze_alternatives
from environment.evidence_semantics.policy import POLICY
from ..runtime.faults import run_attempt, Fault, FaultUnsupported
from ..reporting.faults import render_report_fault
from environment.task_construction.execution.program_ir import ProgramError



def _search_indices(scene, task, product, sources, reports, terminal, bound, limit):
    from ..runtime.faults import report_binding_variants
    groups = defaultdict(list)
    for variant, payload in report_binding_variants(product, sources):
        groups[(payload['field'], payload['row_index'])].append((variant, payload['replacement']))
    preferred_values = defaultdict(list)
    for step in terminal['operator_chain']:
        if step['op'] in {'filter_eq', 'filter_gte'}:
            preferred_values[step['field']].append(step['value'])
    from environment.evidence_semantics.report_surface import delivered_records
    for pid in terminal['depends_on']:
        rows = delivered_records(((reports.get(pid) or {}).get('finish_result') or {}).get('result'))
        if rows and len(rows) == 1:
            for field, value in rows[0]['values'].items(): preferred_values[field].append(value)
    from environment.evidence_semantics.support import solve_public_goal
    public_proof = solve_public_goal(scene, reports)
    selected_rows = set()
    for item in public_proof.get('support_certificate', {}).get('cell_roles', []):
        pid, index, field = item['cell']
        if 'output_value' in item['roles']: selected_rows.add((pid, index))
        if pid == task['task_id'] and 'distinctness' in item['roles']:
            preferred_values[field].append(public_proof['public_operands'][pid][index][field])
    for item in public_proof.get('support_certificate', {}).get('cell_roles', []):
        pid, index, field = item['cell']
        if pid == task['task_id'] and (pid, index) in selected_rows and 'join_membership' in item['roles']:
            preferred_values[field].append(public_proof['public_operands'][pid][index][field])
    queues = defaultdict(deque)
    ordering = sorted(groups.items(), key=lambda item: (item[0][0],
                      (task['task_id'], item[0][1]) not in selected_rows, item[0][1]))
    for (field, index), choices in ordering:
        by_value = {}
        for variant, value in choices: by_value.setdefault(json.dumps(value, sort_keys=True), (variant, value))
        choices = sorted(by_value.values(), key=lambda item: (type(item[1]).__name__, item[1]))
        selected = []
        def add(item):
            if item[0] not in {v for v, _ in selected}: selected.append(item)
        for value in preferred_values[field][:4]:
            for item in choices:
                if type(item[1]) is type(value) and item[1] == value: add(item)
        if choices:
            add(choices[0]); add(choices[-1])
            for i in [len(choices)//4, len(choices)//2, 3*len(choices)//4]: add(choices[i])
        queues[field].append([v for v, _ in selected[:6]])
    # Rotate fields and record locations before spending the remaining budget.
    extra = []
    while any(queues.values()):
        for field in sorted(queues):
            if queues[field]: extra.extend(queues[field].popleft())
    prefix = min(bound, limit if limit is not None else 8)
    indices = list(range(prefix)) + extra + list(range(prefix, bound))
    return list(dict.fromkeys(indices))[:256]


def report_effect_candidates(scene, task, products, reports, *, limit, partition):
    terminal = next(t for t in scene['macro_graph']['tasks'] if t['task_id'] == scene['macro_graph']['terminal_task_id'])
    if task['task_id'] not in terminal['depends_on'] or not task['source_ids']:
        return None
    sources = {sid: scene['world']['sources'][sid] for sid in task['source_ids']}
    bound = min(sum(len(s.get('observations', [])) for s in sources.values())
                * len(task['outputs']['typed_relation']), POLICY.max_input_rows * len(task['outputs']['typed_relation']))
    examined, unique = [], set()
    for variant in _search_indices(scene, task, products[task["task_id"]], sources, reports, terminal, bound, limit):
        try:
            product, runtime = run_attempt(task, parents=[products[p] for p in task['depends_on']],
                sources=sources, fault=Fault(task['task_id'], 'report',
                                           atom_kind='result_summary_conflict', variant_index=variant))
            payload = runtime.get('report_fault_payload') or {}
            if not payload: continue
            key = payload['row_index'], payload['field'], json.dumps(payload['replacement'], sort_keys=True)
            if key in unique: continue
            unique.add(key)
            changed, _ = render_report_fault(reports[task['task_id']], SimpleNamespace(
                product=product, runtime=runtime, status=runtime['status']))
            result = analyze_alternatives(scene, {**reports, task['task_id']: changed}, {task['task_id']})
            anchor = [scene['task_id'], task['task_id'], payload['row_index'], payload['field']]
            descriptor = {'outcome': result['outcome'], 'reason': result['reason'],
                          'mechanisms': result.get('mechanisms', []),
                          'pair_key': hashlib.sha256(json.dumps(anchor).encode()).hexdigest()[:20],
                          'field': payload['field'], 'row_index': payload['row_index']}
            examined.append((variant, descriptor))
        except (FaultUnsupported, ProgramError, ValueError, TypeError, KeyError, IndexError, ZeroDivisionError):
            continue
    if not examined: return None
    wanted = 'invariant' if partition == 'goal_preserving' else 'output_sensitive' if partition == 'goal_disrupting' else None
    for _, desc in examined:
        if desc['outcome'] == 'constraint_sensitive': desc['outcome'] = 'output_sensitive'
    by_pair = defaultdict(set)
    for _, desc in examined: by_pair[desc['pair_key']].add(desc['outcome'])
    for _, desc in examined: desc['paired_effects_available'] = {'invariant', 'output_sensitive'} <= by_pair[desc['pair_key']]
    # Keep bounded legacy positives, then reserve exact same-cell contrast pairs.
    keep = [(v, d) for v, d in examined if (limit is None or v < limit)
            and d['outcome'] == wanted]
    keep = keep[:max(1, limit//2)] if limit is not None else keep
    pairs = defaultdict(list)
    for item in examined:
        if item[1]['paired_effects_available']: pairs[item[1]['pair_key']].append(item)
    for key in sorted(pairs):
        chosen = []
        for effect in ['invariant', 'output_sensitive']:
            chosen.append(next(item for item in pairs[key] if item[1]['outcome'] == effect))
        additions = [item for item in chosen if item[0] not in {v for v, _ in keep}]
        if limit is not None and len(keep) + len(additions) > limit: continue
        keep.extend(additions)
    queues = defaultdict(deque)
    for v, desc in examined:
        if any(v == old for old, _ in keep): continue
        key = (desc['outcome'] != wanted, not desc['paired_effects_available'],
               tuple(desc['mechanisms']), desc['field'])
        queues[key].append((v, desc))
    order = sorted(queues)
    while order and (limit is None or len(keep) < limit):
        preferred = [k for k in order if k[:2] == order[0][:2]]
        for key in preferred:
            if limit is not None and len(keep) >= limit: break
            keep.append(queues[key].popleft())
        order = [k for k in order if queues[k]]
    return keep
