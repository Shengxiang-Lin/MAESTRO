"""Explain evidence effects without turning proof failure into a necessity label."""

def evidence_effect(state, completion, diagnostics):
    if completion is not None:
        return {'outcome': 'invariant' if state.observable_issues() else 'supported',
                'reason': completion['basis'], 'mechanisms': completion.get('impact_mechanisms', [])}
    counterfactual = diagnostics.get('counterfactual_assessment')
    if counterfactual:
        return {'outcome': counterfactual['outcome'], 'reason': counterfactual['reason'],
                'mechanisms': counterfactual.get('mechanisms', [])}
    reason = diagnostics.get('goal_support_status', 'unclassified_evidence_state')
    issues = state.observable_issues()
    kinds = {i.get('kind') for i in issues}
    category = ('required_delivery_unmet' if reason in {'unmet_process_obligation', 'unsupported_process_obligation', 'specialist_delivery_required'} else
                'missing_delivery' if 'missing_delivery' in kinds else
                'incomplete_delivery' if kinds & {'partial_delivery', 'done_but_incomplete'} else
                'budget_exceeded' if 'budget' in reason else
                'unresolved_relationship' if state.active_public_conflicts() else
                'public_input_unparsed' if 'parse' in reason else
                'unsupported_program' if reason in {'unsupported_terminal_chain', 'requires_source', 'unsupported_public_support_trace'} else
                'outside_current_proof_scope')
    return {'outcome': 'not_certified', 'reason': category, 'replay_reason': reason}
