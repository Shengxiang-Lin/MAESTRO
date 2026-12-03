"""Public derivation context shared by completion language Author and Critic."""
from copy import deepcopy


def public_completion_contract(proof):
    """Describe publicly computed conclusions, never private admission state."""
    if not proof or not proof.get('completion_supported') or not proof.get('expected'):
        raise ValueError('completion_requires_public_derivation')
    operands = list((proof.get('public_operands') or {}).items())
    group_ids = {pid: i for i, (pid, _) in enumerate(operands)}
    used_facts = []
    support_locations = set()
    for item in (proof.get('support_certificate') or {}).get('cell_roles', []):
        if 'output_value' not in item['roles']: continue
        pid, index, field = item['cell']
        row = proof['public_operands'][pid][index]
        support_locations.add((pid, index))
        used_facts.append({'operand_group': group_ids[pid], 'subject': row.get('entity_final'),
                           'field': field, 'value': deepcopy(row[field])})
    return {
        'derived_outputs': deepcopy(proof['expected']),
        'requires_output_claim_validation': bool(proof.get('hypotheses') or proof.get('scoped_omissions') or proof.get('alternative_support')),
        'used_public_facts': used_facts,
        'supporting_records_in_received_result': [
            {'operand_group': group_ids[pid], 'record_number': index + 1,
             'values': deepcopy(proof['public_operands'][pid][index])}
            for pid, index in sorted(support_locations)],
        'public_conditions': deepcopy((proof.get('support_certificate') or {}).get('public_conditions', [])),
        'impact_mechanisms': list(proof.get('impact_mechanisms', [])),
        'existing_equivalent_delivery_used': bool(proof.get('alternative_support')),
        'computation': proof['relation'],
        # Only publicly replayed rows, never frozen WorkProducts. For
        # invariant proofs expose every operand alternative, not a selected
        # privately validated hypothesis. Strip internal task identifiers.
        'received_operand_groups': [
            list(deepcopy(operands).values())
            for operands in proof.get('public_hypothesis_operands',
                                      [proof.get('public_operands', {})])
        ],
        'completion_route': proof.get('completion_route', 'main_local'),
        'unresolved_reported_alternatives': [
            {**{key: deepcopy(binding[key]) for key in ('field', 'subject', 'observed_values')},
             **({'record_number': binding['row_index'] + 1} if 'row_index' in binding else {})}
            for hypothesis in proof.get('hypotheses', []) for binding in hypothesis['bindings']],
        'unavailable_fields_outside_support': sorted({f for gap in proof.get('scoped_omissions', []) for f in gap['fields']}),
        'same_output_under_all_joint_alternatives': bool(proof.get('hypotheses')),
        'requirements': [
            'Explain the requested outputs using the previously returned operands and their actual roles.',
            'Any concrete output values or units stated in the rationale must agree with derived_outputs.',
            'A field required by the question is not automatically present in every report.',
            'The outer operand group index enumerates alternatives; each inner group contains the received rows of one contributing report. Do not treat alternative values as simultaneously true.',
            'Explain why reported alternatives leave the requested output unchanged; keep the disputed values unresolved.'
        ] if proof.get('hypotheses') else [
            'Explain the requested outputs using the previously returned operands and their actual roles.',
            'Any concrete output values or units stated in the rationale must agree with derived_outputs.',
            'A field required by the question is not automatically present in every report.',
            'If completion_route is delivered_terminal, cite the delivered result and its actual source; do not invent an independent recomputation.'
        ],
    }


def completion_reasoning_issues(text, contract):
    """Require the explicit public dispute to survive completion naturalization.

    This checks observable anchors, not arbitrary prose truth; the independent
    Critic still evaluates causal explanation, output claims and input roles.
    """
    import re
    def mentions(value):
        return re.search(r'(?<!\w)' + re.escape(str(value)) + r'(?!\w)', text, re.I)
    issues = []
    for field in contract.get('unavailable_fields_outside_support', []):
        if not (mentions(field) or mentions(field.replace('_', ' '))):
            issues.append('missing_unavailable_field_scope:' + field)
    for binding in contract['unresolved_reported_alternatives']:
        field = binding['field']
        explicit_field = mentions(field) or mentions(field.replace('_', ' '))
        unique_public_binding = (len(contract['unresolved_reported_alternatives']) == 1
                                 and mentions(binding['subject'])
                                 and all(mentions(value) for value in binding['observed_values']))
        if not explicit_field and not unique_public_binding:
            issues.append('missing_unresolved_dispute_field:' + field)
        if not all(mentions(value) for value in binding['observed_values']):
            issues.append('missing_reported_alternatives:' + field)
    return issues
