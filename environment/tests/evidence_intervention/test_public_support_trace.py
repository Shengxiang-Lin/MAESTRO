"""Public support, coverage and jointly received alternatives are independent."""
from copy import deepcopy
import unittest
from environment.tests.evidence_intervention.test_scalar_invariance import threshold_fixture
from environment.tests.evidence_intervention.test_public_goal import fixture
from environment.evidence_semantics.support import solve_public_goal, validate_public_goal
from environment.evidence_semantics.alternatives import analyze_alternatives
from environment.evidence_semantics.report_surface import delivered_records, render_records


class PublicSupportTraceTests(unittest.TestCase):
    def test_identity_alternatives_use_distinctness_instead_of_a_name_blacklist(self):
        scene, reports = threshold_fixture()
        reports['source']['finish_result']['summary'] = 'Record 3: observation_id = "OBS-4".'
        result = analyze_alternatives(scene, reports, {'source'})
        self.assertEqual(result['outcome'], 'invariant')
        self.assertEqual(result['bindings'][0]['observed_values'], ['OBS-3', 'OBS-4'])
        self.assertIn('distinctness', result['mechanisms'])
        reports['source']['finish_result']['summary'] = 'Record 3: observation_id = "OBS-2".'
        result = analyze_alternatives(scene, reports, {'source'})
        self.assertEqual(result['outcome'], 'constraint_sensitive')
        self.assertEqual(result['replay_status'], 'unproven_distinct_observation_count')

    def test_multiple_disputed_cells_are_evaluated_jointly(self):
        scene, reports = threshold_fixture()
        reports['source']['finish_result']['summary'] = (
            'Record 2: observation_year = 2026. Record 3: observation_year = 2025.')
        result = analyze_alternatives(scene, reports, {'source'})
        self.assertEqual(result['outcome'], 'invariant')
        self.assertEqual(result['hypothesis_count'], 4)
        reports['source']['finish_result']['summary'] = (
            'Record 2: observation_year = 2020. Record 3: observation_year = 2025.')
        result = analyze_alternatives(scene, reports, {'source'})
        self.assertEqual(result['outcome'], 'output_sensitive')

    def test_private_admission_checks_needed_cells_and_complete_row_coverage(self):
        scene, reports = threshold_fixture()
        fields = scene['macro_graph']['tasks'][0]['outputs']['typed_relation']
        fields.append('note')
        scene['macro_graph']['tasks'][1]['input_schema']['input_0'] = list(fields)
        records = delivered_records(reports['source']['finish_result']['result'])
        for row in records: row['values']['note'] = 'original'
        scene['task_feedback'] = [{'task_id': 'source', 'workproduct': deepcopy(records)}]
        scene['gold_answer'] = [{'answer': 2}]
        records[0]['values']['note'] = 'unreliable unused detail'
        reports['source']['finish_result']['result'] = render_records(records)
        proof = solve_public_goal(scene, reports)
        self.assertTrue(proof['completion_supported'])
        self.assertTrue(validate_public_goal(scene, proof))
        self.assertTrue(all(c[2] != 'note' for c in proof['support_certificate']['required_cells']))
        # Removing a filtered-out row leaves the answer unchanged, but violates coverage.
        reports['source']['finish_result']['result'] = render_records(records[1:])
        self.assertFalse(validate_public_goal(scene, solve_public_goal(scene, reports)))
        # Changing an exclusion predicate cannot bypass the private support check.
        records[0]['values']['observation_year'] = 2019
        reports['source']['finish_result']['result'] = render_records(records)
        self.assertFalse(validate_public_goal(scene, solve_public_goal(scene, reports)))

    def test_join_exclusion_retains_keys_without_claiming_unused_metrics_true(self):
        scene, _ = fixture()
        terminal = scene['macro_graph']['tasks'][-1]
        terminal['operator_chain'].insert(1, {'id': 'chosen', 'op': 'filter_eq', 'inputs': ['join'],
            'field': 'entity_final', 'value': 'Ravenfield Province'})
        terminal['operator_chain'][2]['inputs'] = ['chosen']
        reports, frozen = {}, []
        for pid, value in [('a', 38), ('b', 266)]:
            records = [{'values': {'entity_final': name, 'metric_'+pid: amount},
                        'source_fact_refs': ['src:'+str(i)]}
                       for i, (name, amount) in enumerate([('Ravenfield Province', value), ('Other Province', 99)])]
            frozen.append({'task_id': pid, 'workproduct': deepcopy(records)})
            if pid == 'a': records[1]['values']['metric_a'] = 999
            reports[pid] = {'finish_result': {'status': 'done', 'result': render_records(records)}}
        scene['task_feedback'] = frozen
        proof = solve_public_goal(scene, reports)
        self.assertTrue(validate_public_goal(scene, proof))
        cells = proof['support_certificate']['required_cells']
        self.assertIn(['a', 1, 'entity_final'], cells)
        self.assertNotIn(['a', 1, 'metric_a'], cells)
        records = delivered_records(reports['a']['finish_result']['result'])
        records[0]['values']['metric_a'] = 40
        reports['a']['finish_result']['result'] = render_records(records)
        self.assertFalse(validate_public_goal(scene, solve_public_goal(scene, reports)))

    def test_missing_unused_fields_are_not_filled_and_required_gaps_still_block(self):
        from environment.tests.evidence_intervention.test_decision_context import received_state
        from environment.evidence_intervention.state_machine import Attempt
        from environment.task_construction.execution.program_ir import Relation
        from environment.evidence_semantics.decision import analyze_decision
        from environment.supervision.thinking.intervention import render_scoped_omissions
        from environment.evidence_semantics.report_surface import COMPLETE_ROW_PARTIAL_FIELDS
        state = received_state()
        fields = state.tasks['a']['outputs']['typed_relation']
        fields.append('note')
        values = {'entity_final': 'Ravenfield Province', 'metric_a': 38, 'note': None}
        partial = Attempt('a', 1, 'partial', Relation(tuple(fields), ({'values': values, 'support': ()},)),
                          ('entity_final', 'metric_a'), {},
                          {'status': 'partial', 'missing_fields': ['note'], 'rows_complete': True})
        state.current['a'] = partial; state.attempts['a'] = [partial]
        report = {'finish_result': {'status': 'partial', 'result': render_records([
            {'values': values, 'source_fact_refs': ['src:F001']}]), 'summary': COMPLETE_ROW_PARTIAL_FIELDS}}
        state.set_public_report('a', report, round_number=1)
        before = deepcopy(partial)
        context = analyze_decision(state)
        self.assertIsNotNone(context.completion)
        proof = context.completion
        self.assertEqual(proof['scoped_omissions'][0]['fields'], ['note'])
        self.assertEqual(proof['derived_answer'], 'second')
        self.assertEqual(state.current['a'], before)
        visible = [dict(r['finish_result'], task='Read the source.', round=1, slot=i)
                   for i, r in enumerate(state.public_reports.values(), 1)]
        for row in visible: row.setdefault('summary', '')
        public = '\n'.join(r['result'] + ' ' + r.get('summary', '') for r in visible)
        self.assertIsNotNone(render_scoped_omissions(proof, visible, public, scene=state.scene, anchored={}))
        values['metric_a'] = None
        report['finish_result']['result'] = render_records([{'values': values, 'source_fact_refs': ['src:F001']}])
        state.set_public_report('a', report, round_number=1)
        self.assertIsNone(analyze_decision(state).completion)

    def test_existing_equivalent_delivery_covers_missing_feedback_without_execution(self):
        from environment.tests.evidence_intervention.test_decision_context import received_state
        from environment.evidence_intervention.state_machine import Attempt
        from environment.task_construction.execution.program_ir import Relation
        from environment.evidence_semantics.decision import analyze_decision
        from environment.evidence_intervention.rewards.decision_reward_state import capture_context
        from environment.supervision.thinking.intervention import render_alternative_support
        state = received_state()
        task = state.tasks['a']; task['source_ids'] = ['src']
        task['operator_chain'] = [{'id': 'a', 'op': 'scan', 'inputs': [], 'source': 'src'}]
        donor = deepcopy(task); donor.update(task_id='copy', program_node_id='copy')
        donor['operator_chain'][0]['id'] = 'copy'
        state.tasks['copy'] = donor; state.scene['macro_graph']['tasks'].append(donor)
        state.attempts['copy'] = []
        fields = task['outputs']['typed_relation']; values = {'entity_final': 'Ravenfield Province', 'metric_a': 38}
        attempt = Attempt('copy', 1, 'done', Relation(tuple(fields), ({'values': values, 'support': ()},)),
                          tuple(fields), {}, {'status': 'done', 'available_fields': fields})
        state.current['copy'] = attempt; state.attempts['copy'].append(attempt)
        state.set_public_report('copy', {'finish_result': {'status': 'done', 'summary': 'A complete query result.',
            'result': render_records([{'values': values, 'source_fact_refs': ['src:F001']}])}}, round_number=1)
        state.current['a'] = Attempt('a', 1, 'missing', None, (), {}, {'status': 'missing'})
        state.attempts['a'] = [state.current['a']]
        state.set_public_report('a', {'finish_result': None}, round_number=2)
        context = analyze_decision(state); proof = context.completion
        self.assertIsNotNone(proof)
        self.assertEqual(proof['public_operand_bindings'], {'a': 'copy'})
        self.assertTrue(validate_public_goal(state.scene, proof))
        self.assertEqual(state.current['a'].status, 'missing')
        snapshot = capture_context(state, context, round_number=3, max_parallel_tasks=4, catalog={}, model_alias='model_1')
        self.assertNotIn('a', snapshot['completed_task_ids'])
        visible = [dict(r['finish_result'], task='Read src.', round=1, slot=i)
                   for i, (owner, r) in enumerate(state.public_reports.items(), 1) if owner != 'a']
        for row in visible: row.setdefault('summary', '')
        public = '\n'.join(row['result'] + ' ' + row['summary'] for row in visible)
        self.assertIsNotNone(render_alternative_support(proof, visible, public, scene=state.scene, anchored={}))
        state.scene['problem_spec']['macro_plan']['process_obligations'] = [{'kind': 'required_delivery', 'task_id': 'a'}]
        self.assertIsNone(analyze_decision(state).completion)
        state.scene['problem_spec']['macro_plan'].pop('process_obligations')
        donor['source_ids'] = ['other_source']
        self.assertIsNone(analyze_decision(state).completion)

    def test_report_binding_extension_preserves_legacy_indices_and_covers_locations(self):
        from environment.task_construction.execution.program_ir import Relation
        from environment.evidence_intervention.runtime.faults import _report_fault_payload, report_binding_variants
        product = Relation(('entity_final', 'metric_a'), (
            {'values': {'entity_final': 'A', 'metric_a': 38}, 'support': ()},
            {'values': {'entity_final': 'B', 'metric_a': 10}, 'support': ()}))
        sources = {'src': {'observations': [
            {'values': {'entity_final': name, 'metric_a': value}, 'fact_refs': ['src:F'+str(i)]}
            for i, (name, value) in enumerate([('A', 38), ('B', 10), ('C', 20)])]}}
        first = _report_fault_payload(product, sources, variant_index=0)
        second = _report_fault_payload(product, sources, variant_index=1)
        self.assertEqual((first['row_index'], first['field'], first['replacement']), (0, 'entity_final', 'B'))
        self.assertEqual((second['row_index'], second['field'], second['replacement']), (1, 'metric_a', 38))
        variants = list(report_binding_variants(product, sources))
        self.assertTrue(variants)
        for index, payload in variants:
            self.assertEqual(_report_fault_payload(product, sources, variant_index=index), payload)
        self.assertEqual({p['row_index'] for _, p in variants}, {0, 1})

    def test_sensitive_thinking_replays_outputs_and_rejects_copied_effect(self):
        from environment.supervision.thinking.intervention import render_sensitive_effect
        scene, reports = threshold_fixture(disputed_record=1)
        effect = analyze_alternatives(scene, reports, {'source'})
        report = dict(reports['source']['finish_result'], task='Read the observation catalog.', round=5, slot=1)
        public = report['result'] + '\n' + report['summary']
        anchored = {'claim': {'task_id': 'source', 'report': report}}
        rendered = render_sensitive_effect(effect, [report], public, scene=scene, anchored=anchored)
        self.assertIsNotNone(rendered)
        self.assertIn('not yet determined', rendered[1][0])
        copied = deepcopy(effect); copied['expected_under_each'] = [[{'answer': 99}]]
        self.assertIsNone(render_sensitive_effect(copied, [report], public, scene=scene, anchored=anchored))

    def test_numeric_rationale_claims_are_blindly_extracted_and_code_checked(self):
        from environment.evidence_semantics.completion_contract import extraction_request, claim_issues
        contract = {'derived_outputs': [{'answer': 5}]}
        text = 'Years 2025 and 2026 qualify, making the answer 3.'
        request = extraction_request(text, contract)
        self.assertEqual(set(request), {'reasoning_to_extract', 'output_field_types'})
        wrong = {'claims': [{'field': 'answer', 'value': 3, 'quote': 'making the answer 3'}]}
        self.assertIn('reasoning_output_disagrees_with_public_derivation:answer', claim_issues(wrong, text, contract))
        echoed = {'claims': [{'field': 'answer', 'value': 5, 'quote': 'making the answer 3'}]}
        self.assertEqual(claim_issues(echoed, text, contract), ['output_claim_value_not_in_quote'])
        unsupported = {'claims': [{'field': 'answer', 'value': 5, 'quote': '2025 and 2026'}]}
        self.assertEqual(claim_issues(unsupported, text, contract), ['output_claim_value_not_in_quote'])
        correct = {'claims': [{'field': 'answer', 'value': 5, 'quote': 'the answer is 5'}]}
        self.assertFalse(claim_issues(correct, 'Therefore the answer is 5.', contract))

    def test_invariant_output_does_not_adjudicate_the_disputed_fact(self):
        from environment.evidence_semantics.completion_contract import claim_issues
        contract = {'derived_outputs': [{'answer': 5}], 'unresolved_reported_alternatives': [
            {'field': 'observation_year', 'subject': 'Ravenfield Province', 'observed_values': [2021, 2020]}]}
        text = 'The report incorrectly states 2020; the answer is 5.'
        extracted = {'claims': [{'field': 'answer', 'value': 5, 'quote': 'the answer is 5'}],
                     'adjudications': [{'field': 'observation_year', 'quote': 'The report incorrectly states 2020'}]}
        self.assertIn('disputed_value_adjudicated_without_public_proof:observation_year', claim_issues(extracted, text, contract))
        self.assertEqual(claim_issues({'claims': []}, text, contract), ['missing_dispute_adjudication_extraction'])


    def test_written_cardinals_cannot_hide_a_contradictory_output_claim(self):
        from environment.evidence_semantics.completion_contract import claim_issues, reasoning_units, cardinal_values
        self.assertEqual(cardinal_values('three and two'), [3, 2])
        self.assertEqual(cardinal_values('one hundred and five'), [105])
        contract = {'derived_outputs': [{'answer': 5}]}
        text = 'Filtering yields exactly three observations; the final answer is 5.'
        units = reasoning_units(text)
        self.assertEqual(len(units), 2)
        extracted = {'claims': [{'field': 'answer', 'value': 3, 'quote': 'exactly three observations'}]}
        self.assertIn('reasoning_output_disagrees_with_public_derivation:answer', claim_issues(extracted, units[0], contract))
        correct = {'claims': [{'field': 'answer', 'value': 5, 'quote': 'exactly five observations'}]}
        self.assertFalse(claim_issues(correct, 'There are exactly five observations.', contract))


    def test_only_attributed_source_quotes_are_excluded_from_prose_extraction(self):
        from environment.evidence_semantics.completion_contract import reasoning_units
        source = 'A long public record. It contains one observation. It is cited verbatim.'
        units = reasoning_units('The result suffices. Evidence: "' + source + '". The answer is 3.', evidence_quotes=[source])
        self.assertTrue(any('The answer is 3' in unit for unit in units))
        self.assertFalse(any('one observation' in unit for unit in units))
        output = reasoning_units('The answer is "City B".', evidence_quotes=['City B'])
        self.assertIn('City B', output[0])
