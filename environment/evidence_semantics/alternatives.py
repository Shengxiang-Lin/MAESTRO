"""Bound explicit received alternatives and replay them jointly through the IR."""
from copy import deepcopy
from itertools import product
import math
from environment.evidence_intervention.reporting.surface import delivered_records, render_records
from environment.evidence_intervention.inspection.claim_comparison import public_report_conflicts
from .policy import POLICY, SEMANTICS_VERSION


def _literal(text, actual):
    import re
    if type(actual) is int and re.fullmatch(r'-?\d+', text): return int(text)
    if type(actual) is float:
        value = float(text)
        if math.isfinite(value): return value
    if isinstance(actual, str): return text
    raise ValueError('unsupported_reported_type')


def analyze_alternatives(scene, reports, affected, *, policy=POLICY):
    """Return an invariance proof, output sensitivity witness, or unknown.

    Identity alternatives use the same query semantics as measurements. No
    unsupported branch is silently dropped or declared invariant.
    """
    from .support import solve_public_goal, answer_text
    tasks = {t['task_id']: t for t in scene['macro_graph']['tasks']}
    tid = scene['macro_graph']['terminal_task_id']
    def unknown(reason, **details): return {'outcome': 'unknown', 'reason': reason, **details}
    if not policy.allow_local_derivation: return unknown('capability_disabled')
    if not affected or not set(affected) <= set(tasks[tid]['depends_on']):
        return unknown('outside_supported_dependency_cone')
    bindings, row_sets = [], {}
    for owner in sorted(affected):
        if owner not in reports: return unknown('missing_public_input', task_id=owner)
        findings = public_report_conflicts(reports[owner])
        if not findings or any(f['kind'] != 'result_summary_disagreement' for f in findings):
            return unknown('unsupported_conflict_form', task_id=owner)
        rows = delivered_records((reports[owner].get('finish_result') or {}).get('result'))
        if not rows or len(rows) > policy.max_input_rows: return unknown('unparsed_or_oversized_input', task_id=owner)
        row_sets[owner] = rows
        cells = {}
        for finding in findings:
            field = finding['field']
            if field not in tasks[owner]['outputs']['typed_relation']: return unknown('unbound_field')
            matches = [i for i, r in enumerate(rows)
                       if field in r['values']
                       and r['values'].get('entity_final', finding['subject']) == finding['subject']
                       and set(r.get('source_fact_refs', [])) == set(finding['source_fact_refs'])]
            if len(matches) != 1: return unknown('ambiguous_record_binding', task_id=owner, field=field)
            index = matches[0]; actual = rows[index]['values'][field]
            # Findings contain display-normalized strings. Rebind the original
            # typed Summary literal; identifiers must retain case and spelling.
            from environment.evidence_intervention.inspection.claim_comparison import (
                _explicit_values, _subject_rows, _display)
            summary = (reports[owner].get('finish_result') or {}).get('summary') or ''
            raw_values = []
            for match, value in _explicit_values(summary, field):
                selected = _subject_rows(summary[:match.start()], rows)
                if (selected and len(selected) == 1 and selected[0] is rows[index]
                        and _display(value) == finding['summary_value']):
                    raw_values.append(value)
            if len(raw_values) != 1 or _display(actual) != finding['result_value']:
                return unknown('reported_value_binding_mismatch')
            alternate = raw_values[0]
            if isinstance(alternate, str) and type(actual) in (int, float):
                try: alternate = _literal(alternate, actual)
                except (ValueError, TypeError, OverflowError): return unknown('unsupported_reported_literal')
            numeric = type(actual) in (int, float) and type(alternate) in (int, float)
            if (not numeric and type(actual) is not type(alternate)
                    or type(alternate) is bool
                    or numeric and not math.isfinite(alternate)):
                return unknown('unsupported_reported_literal')
            values = [actual, alternate]
            refs = rows[index].get('source_fact_refs', [])
            if not any(ref.split(':', 1)[0] in tasks[owner]['source_ids'] for ref in refs):
                return unknown('unbound_acquisition_source')
            key = index, field
            if key not in cells:
                cells[key] = {'task_id': owner, 'field': field, 'subject': finding['subject'],
                              'row_index': index, 'observed_values': [actual]}
            for value in values:
                if value not in cells[key]['observed_values']: cells[key]['observed_values'].append(value)
        bindings.extend(cells[k] for k in sorted(cells))
    count = math.prod(len(b['observed_values']) for b in bindings)
    if count > policy.max_hypotheses: return unknown('hypothesis_budget_exceeded', hypothesis_count=count)
    proofs = []
    for choices in product(*(b['observed_values'] for b in bindings)):
        changed = deepcopy(reports); rows = deepcopy(row_sets)
        for binding, value in zip(bindings, choices):
            rows[binding['task_id']][binding['row_index']]['values'][binding['field']] = value
        for owner, records in rows.items(): changed[owner]['finish_result']['result'] = render_records(records)
        proof = solve_public_goal(scene, changed, policy=policy)
        if not proof.get('completion_supported'):
            if proofs and proof['status'] in {'ambiguous_goal_binding', 'ambiguous_goal_output',
                                              'unproven_distinct_observation_count'}:
                return {'outcome': 'constraint_sensitive', 'reason': 'public_alternative_breaks_required_constraint',
                        'replay_status': proof['status'], 'hypothesis_count': count,
                        'bindings': bindings, 'mechanisms': ['required_constraint'],
                        'witness_operands': {pid: [r['values'] for r in records] for pid, records in rows.items()}}
            return unknown('alternative_not_supported', replay_status=proof['status'], hypothesis_count=count)
        proofs.append(proof)
    roles = {tuple(item['cell']): item['roles'] for item in proofs[0]['support_certificate']['cell_roles']}
    mechanisms = set()
    for binding in bindings:
        labels = roles.get((binding['task_id'], binding['row_index'], binding['field']), [])
        mechanisms.add('unused_value' if not labels else
                       'predicate_membership' if 'filter_membership' in labels else
                       'relation_membership' if 'join_membership' in labels else
                       'distinctness' if 'distinctness' in labels else 'computed_conclusion')
    common = {'mechanisms': sorted(mechanisms), 'bindings': bindings, 'hypothesis_count': count}
    if any(p['expected'] != proofs[0]['expected'] for p in proofs[1:]):
        return {'outcome': 'output_sensitive', 'reason': 'public_alternatives_change_output',
                'expected_under_each': [p['expected'] for p in proofs], **common}
    primary = proofs[0]
    proof = {'status': 'satisfied', 'basis': 'public_goal_hypothesis_invariance',
             'semantics_version': SEMANTICS_VERSION, 'capability_policy': policy.as_dict(),
             'completion_route': 'main_local', 'completion_supported': True,
             'terminal_task_id': tid, 'supporting_task_ids': primary['supporting_task_ids'],
             'relation': primary['relation'], 'public_operands': primary['public_operands'],
             'expected': primary['expected'], 'derived_answer': answer_text(primary['expected']),
             'bypassed_repairs': sorted(affected), 'nonblocking_proofs': [],
             'support_certificate': primary['support_certificate'], 'impact_mechanisms': sorted(mechanisms),
             'hypotheses': [{'bindings': bindings, 'count': count, 'expected_under_each': [p['expected'] for p in proofs]}],
             'public_hypothesis_operands': [p['public_operands'] for p in proofs]}
    return {'outcome': 'invariant', 'reason': 'all_public_alternatives_preserve_output', 'proof': proof, **common}
