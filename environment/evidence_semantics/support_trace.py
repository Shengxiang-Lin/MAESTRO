"""Public support certificates and equivalent received operand bindings.

Control dependencies include excluded records, join compatibility and distinct
observation checks. A selected-row lineage alone cannot prove a complete count.
"""
from collections import Counter
from copy import deepcopy
import hashlib
import json

from .public_records import parse_goal_rows
from .claim_comparison import public_report_conflicts
from .report_surface import delivered_records, COMPLETE_ROW_PARTIAL_FIELDS
from environment.task_construction.execution.program_ir import Relation, _apply

SCHEMA = 'maestro.public_support.v3'


def trace_support(scene, operands, expected, *, max_rows=4096):
    graph = scene['macro_graph']
    tasks = {t['task_id']: t for t in graph['tasks']}
    terminal = tasks[graph['terminal_task_id']]
    tables, lineage, controls, roles = {}, {}, set(), {}
    def role(cells, name):
        for cell in cells:
            roles.setdefault(cell, set()).add(name)
    for pid, node in zip(terminal['depends_on'], terminal['external_inputs']):
        rows = operands[pid]
        fields = tasks[pid]['outputs']['typed_relation']
        tables[node] = Relation(tuple(fields), tuple({'values': r, 'support': (pid,)} for r in rows))
        lineage[node] = [{f: {(pid, i, f)} for f in fields} for i in range(len(rows))]
    for step in terminal['operator_chain']:
        op = step['op']; ids = step['inputs']; ins = [tables[k] for k in ids]
        deps = [lineage[k] for k in ids]
        if op == 'join' and len(ins[0].rows) * len(ins[1].rows) > max_rows:
            raise ValueError('support_join_budget_exceeded')
        out = _apply(step, ins)
        if len(out.rows) > max_rows:
            raise ValueError('support_row_budget_exceeded')
        dest = []
        def retain(index, fields=None):
            return {f: set(c) for f, c in deps[0][index].items() if fields is None or f in fields}
        if op == 'join':
            shared = set(ins[0].columns) & set(ins[1].columns)
            for side, key in [(0, step['left_on']), (1, step['right_on'])]:
                for dep in deps[side]:
                    for field in shared | {key}:
                        controls.update(dep[field]); role(dep[field], 'join_membership')
            for i, a in enumerate(ins[0].rows):
                for j, b in enumerate(ins[1].rows):
                    if (a['values'][step['left_on']] == b['values'][step['right_on']]
                            and all(a['values'][f] == b['values'][f] for f in shared)):
                        merged = {f: set(c) for f, c in deps[0][i].items()}
                        for f, c in deps[1][j].items(): merged.setdefault(f, set()).update(c)
                        dest.append(merged)
        elif op in {'filter_eq', 'filter_gte'}:
            field = step['field']
            for i, row in enumerate(ins[0].rows):
                controls.update(deps[0][i][field]); role(deps[0][i][field], 'filter_membership')
                kept = row['values'][field] == step['value'] if op == 'filter_eq' else row['values'][field] >= step['value']
                if kept: dest.append(retain(i))
        elif op == 'project':
            renames = step.get('rename_fields', {})
            dest = [{renames.get(f, f): set(dep[f]) for f in step['fields']} for dep in deps[0]]
        elif op == 'unique':
            for dep in deps[0]:
                for cells in dep.values(): controls.update(cells); role(cells, 'distinctness')
            for row in out.rows:
                matches = [i for i, src in enumerate(ins[0].rows) if src['values'] == row['values']]
                dest.append({f: set().union(*(deps[0][i][f] for i in matches)) for f in out.columns})
        elif op == 'group_count':
            field = step['field']
            for dep in deps[0]:
                for f in (field, 'observation_id'):
                    controls.update(dep[f]); role(dep[f], 'count_membership' if f == field else 'distinctness')
            for row in out.rows:
                matches = [i for i, src in enumerate(ins[0].rows) if src['values'][field] == row['values'][field]]
                cells = set().union(*(deps[0][i][field] | deps[0][i]['observation_id'] for i in matches))
                dest.append({field: cells, 'count': cells})
        elif op == 'goal_compute':
            for i in range(len(ins[0].rows)):
                dep = retain(i)
                fields = (['latitude_a', 'longitude_a', 'latitude_b', 'longitude_b']
                          if step['goal_operation']['op'] == 'geographic_distance' else step['input_fields'])
                cells = set().union(*(dep[f] for f in fields))
                role(cells, 'goal_computation'); dep[step['output_field']] = cells; dest.append(dep)
        elif op == 'goal_format':
            dest = [{'answer': set().union(*(dep[f] for f in step['bindings'].values()))} for dep in deps[0]]
        else:
            raise ValueError('unsupported_support_operator:' + op)
        if len(dest) != len(out.rows): raise ValueError('support_execution_mismatch')
        tables[step['id']] = out; lineage[step['id']] = dest
    final = terminal['program_node_id']
    if [r['values'] for r in tables[final].rows] != expected:
        raise ValueError('support_expected_mismatch')
    output_cells = set().union(*(cells for dep in lineage[final] for cells in dep.values()))
    role(output_cells, 'output_value')
    required = controls | output_cells
    if any(operands[pid][index][field] is None for pid, index, field in required):
        raise ValueError('required_public_cell_missing')
    unresolved = {(pid, i, field) for pid, rows in operands.items()
                  for i, row in enumerate(rows) for field, value in row.items() if value is None}
    conditions = [{'field': step['field'], 'relation': 'at_least' if step['op'] == 'filter_gte' else 'equals',
                   'value': step['value']} for step in terminal['operator_chain'] if step['op'] in {'filter_eq', 'filter_gte'}]
    return {'schema': SCHEMA, 'public_conditions': conditions, 'required_cells': [list(c) for c in sorted(required)],
            'control_cells': [list(c) for c in sorted(controls)],
            'unresolved_cells': [list(c) for c in sorted(unresolved)],
            'cell_roles': [{'cell': list(c), 'roles': sorted(v)} for c, v in sorted(roles.items())],
            'complete_relations': [{'task_id': pid, 'row_count': len(rows)} for pid, rows in sorted(operands.items())]}


def validates_frozen_support(operands, frozen, certificate):
    """Private veto: full coverage plus a bijection preserving required cells.

    Unused values may be unreliable; required values, selection controls and
    complete relation cardinality must still match independently frozen evidence.
    """
    required = {}
    for pid, index, field in certificate['required_cells']:
        required.setdefault((pid, index), set()).add(field)
    for pid, rows in operands.items():
        baseline = frozen.get(pid)
        if baseline is None or len(rows) != len(baseline): return False
        groups = {}
        for i, row in enumerate(rows):
            fields = tuple(sorted(required.get((pid, i), set())))
            groups.setdefault(fields, []).append((i, row))
        # Most tables use one common required projection. Avoid quadratic work.
        if len(groups) == 1:
            fields = next(iter(groups))
            import json
            def bag(rs): return Counter(json.dumps([r[f] for f in fields], sort_keys=True, allow_nan=False) for r in rs)
            if bag(rows) != bag(baseline): return False
            continue
        matches = [[j for j, old in enumerate(baseline)
                    if all(row[f] == old.get(f) for f in required.get((pid, i), set()))]
                   for i, row in enumerate(rows)]
        assigned = {}
        def augment(i, seen):
            for j in matches[i]:
                if j in seen: continue
                seen.add(j)
                if j not in assigned or augment(assigned[j], seen):
                    assigned[j] = i; return True
            return False
        if not all(augment(i, set()) for i in sorted(range(len(rows)), key=lambda i: len(matches[i]))): return False
    return True


def scoped_omissions(proof, reports):
    """Bind explicit complete-row field gaps outside the public dependency cone."""
    cert = proof.get('support_certificate') or {}
    required = {tuple(c) for c in cert.get('required_cells', [])}
    grouped = {}
    for pid, index, field in cert.get('unresolved_cells', []):
        if (pid, index, field) in required: return []
        finish = (reports.get(pid) or {}).get('finish_result') or {}
        if COMPLETE_ROW_PARTIAL_FIELDS not in (finish.get('summary') or ''): return []
        grouped.setdefault(pid, []).append([index, field])
    return [{'task_id': pid, 'missing_cells': cells, 'fields': sorted({c[1] for c in cells})}
            for pid, cells in sorted(grouped.items())]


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
