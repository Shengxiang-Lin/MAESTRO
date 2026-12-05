"""Public scalar alternatives must be jointly evaluated and independently rendered."""
from copy import deepcopy
import unittest
from environment.evidence_semantics.support import prove_public_invariance
from environment.evidence_intervention.reporting.surface import render_records
from environment.supervision.thinking.intervention import render_invariant_completion


def threshold_fixture(*, disputed_record=3, alternate=2025):
    fields = ['entity_final', 'observation_id', 'observation_year']
    source = {'task_id': 'source', 'program_node_id': 'observations',
              'depends_on': [], 'source_ids': ['catalog'], 'outputs': {'typed_relation': fields}}
    terminal = {'task_id': 'terminal', 'program_node_id': 'format',
                'depends_on': ['source'], 'source_ids': [], 'external_inputs': ['observations'],
                'input_schema': {'input_0': fields}, 'outputs': {'typed_relation': ['answer']},
                'operator_chain': [
                    {'id': 'recent', 'op': 'filter_gte', 'inputs': ['observations'], 'field': 'observation_year', 'value': 2025},
                    {'id': 'count', 'op': 'group_count', 'inputs': ['recent'], 'field': 'entity_final'},
                    {'id': 'format', 'op': 'goal_format', 'inputs': ['count'], 'output_kind': 'single_number',
                     'field_types': {'answer': 'int'}, 'bindings': {'answer': 'count'}, 'output_field': 'answer'}]}
    scene = {'macro_graph': {'terminal_task_id': 'terminal', 'tasks': [source, terminal]},
             'problem_spec': {'macro_plan': {'goal_spec': {'operations': [], 'output_spec': {
                 'kind': 'single_number', 'fields': {'answer': 'int'}, 'bindings': {'answer': 'count'}}}}}}
    rows = [{'values': {'entity_final': 'Ravenfield Province', 'observation_id': 'OBS-'+str(i),
                        'observation_year': year}, 'source_fact_refs': ['catalog:F00'+str(i)]}
            for i, year in enumerate([2020, 2025, 2026], 1)]
    report = {'finish_result': {'status': 'done', 'result': render_records(rows),
                               'summary': f'Record {disputed_record}: observation_year = "{alternate}".'}}
    return scene, {'source': report}


class ScalarInvarianceTests(unittest.TestCase):
    def test_same_side_and_threshold_crossing_use_the_same_program(self):
        scene, reports = threshold_fixture()
        proof = prove_public_invariance(scene, reports, {'source'})
        self.assertIsNotNone(proof)
        self.assertEqual(proof['expected'], [{'answer': 2}])
        self.assertEqual(proof['hypotheses'][0]['bindings'][0]['row_index'], 2)
        scene, reports = threshold_fixture(disputed_record=1)
        self.assertIsNone(prove_public_invariance(scene, reports, {'source'}))

    def test_exact_record_binding_despite_repeated_values(self):
        scene, reports = threshold_fixture(disputed_record=3, alternate=2027)
        report = reports['source']['finish_result']
        report['result'] = report['result'].replace('2025', '2026')
        proof = prove_public_invariance(scene, reports, {'source'})
        self.assertIsNotNone(proof)
        self.assertEqual(proof['hypotheses'][0]['bindings'][0]['row_index'], 2)

    def test_ambiguous_identity_changes_and_unbound_sources_do_not_prove_invariance(self):
        scene, reports = threshold_fixture()
        reports['source']['finish_result']['summary'] = 'Record 3: observation_id = "OBS-2".'
        self.assertIsNone(prove_public_invariance(scene, reports, {'source'}))
        scene, reports = threshold_fixture()
        scene['macro_graph']['tasks'][0]['source_ids'] = ['unrelated']
        self.assertIsNone(prove_public_invariance(scene, reports, {'source'}))

    def test_render_recomputes_from_visible_reports_and_rejects_copied_proof(self):
        scene, reports = threshold_fixture()
        proof = prove_public_invariance(scene, reports, {'source'})
        finish = reports['source']['finish_result']
        visible = dict(finish, task='Read catalog observations.', round=5, slot=1)
        public = visible['task'] + '\n' + finish['result'] + '\n' + finish['summary']
        rendered = render_invariant_completion(proof, [visible], public, scene=scene, anchored={})
        self.assertIsNotNone(rendered)
        self.assertIn('remains unresolved', rendered[0][0])
        changed = deepcopy(visible)
        changed['summary'] = 'Record 3: observation_year = "2020".'
        self.assertIsNone(render_invariant_completion(proof, [changed], public, scene=scene, anchored={}))
        self.assertIsNone(render_invariant_completion(proof, [visible, visible], public, scene=scene, anchored={}))
        copied = deepcopy(proof); copied['expected'] = [{'answer': 99}]
        self.assertIsNone(render_invariant_completion(copied, [visible], public, scene=scene, anchored={}))


    def test_operator_completion_replays_invariant_count_and_rejects_changed_history(self):
        from environment.supervision.thinking.witnesses import completion_operation_evidence
        from environment.evidence_semantics.support import answer_text
        scene, reports = threshold_fixture()
        proof = prove_public_invariance(scene, reports, {'source'})
        visible = dict(reports['source']['finish_result'],
                       task='Return observation_year and entity_final from catalog.', round=5, slot=1)
        public = visible['task'] + '\n' + visible['result'] + '\n' + visible['summary']
        action = {'params': {'answer': answer_text(proof['expected'])},
                  'reasoning': 'Incorrect breakdown of observation years.'}
        result = completion_operation_evidence(proof, action, [visible], public,
                                               scene=scene, anchored={})
        self.assertIsNotNone(result)
        lines, slots = result
        self.assertEqual(slots, {(5, 1)})
        text = ' '.join(lines)
        self.assertIn('retains 2 of 3 rows', text)
        self.assertIn('supports 2', text)
        self.assertNotIn('OBS-', text)
        self.assertNotIn('Incorrect breakdown', text)
        changed = dict(visible, summary='Record 3: observation_year = "2020".')
        changed_public = changed['task'] + '\n' + changed['result'] + '\n' + changed['summary']
        self.assertIsNone(completion_operation_evidence(
            proof, action, [changed], changed_public, scene=scene, anchored={}))
        wrong = deepcopy(action)
        wrong['params']['answer'] = '999'
        self.assertIsNone(completion_operation_evidence(
            proof, wrong, [visible], public, scene=scene, anchored={}))

    def test_operator_completion_replays_ordinary_public_operands(self):
        from environment.supervision.thinking.witnesses import completion_operation_evidence
        from environment.evidence_semantics.support import solve_public_goal, answer_text
        scene, reports = threshold_fixture()
        reports['source']['finish_result']['summary'] = ''
        proof = solve_public_goal(scene, reports)
        self.assertTrue(proof['completion_supported'])
        proof['completion_route'] = 'main_local'
        visible = dict(reports['source']['finish_result'],
                       task='Return entity_final and observation_year from catalog.', round=5, slot=1)
        public = visible['task'] + '\n' + visible['result']
        action = {'params': {'answer': answer_text(proof['expected'])}}
        result = completion_operation_evidence(proof, action, [visible], public,
                                               scene=scene, anchored={})
        self.assertIsNotNone(result)
        self.assertIn('retains 2 of 3 rows', ' '.join(result[0]))
        self.assertIsNone(completion_operation_evidence(
            proof, action, [visible, visible], public, scene=scene, anchored={}))


class CompletionContractTests(unittest.TestCase):
    def test_public_contract_requires_actual_alternatives_without_private_fields(self):
        from environment.evidence_semantics.completion_contract import (
            public_completion_contract, completion_reasoning_issues)
        scene, reports = threshold_fixture()
        proof = prove_public_invariance(scene, reports, {'source'})
        contract = public_completion_contract(proof)
        self.assertEqual(contract['derived_outputs'], [{'answer': 2}])
        self.assertNotIn('bypassed_repairs', contract)
        self.assertNotIn('capability_policy', contract)
        self.assertTrue(completion_reasoning_issues('The observation years vary; we can finish.', contract))
        self.assertFalse(completion_reasoning_issues(
            'The observation_year dispute is 2026 versus 2025. Both satisfy the threshold; the requested count remains 2, while the exact year is unresolved.', contract))

    def test_author_and_critic_receive_identical_public_derivation(self):
        import json
        from environment.evidence_semantics.completion_contract import public_completion_contract
        from environment.evidence_intervention.inspection.goal_assessment import completion_template
        from environment.trajectory_synthesis.main.action.completion import author_complete_action
        scene, reports = threshold_fixture()
        proof = prove_public_invariance(scene, reports, {'source'})
        template = completion_template(proof, reports)
        template['reasoning'] = ('The observation_year is reported as 2026 versus 2025. '
            'Both satisfy the threshold and yield a count of 2; the disputed year remains unresolved. '
            + template['reasoning'])
        contract = public_completion_contract(proof)
        requests = []
        class Author:
            def complete_json(self, system, request):
                requests.append(json.loads(request))
                return {'reasoning': template['reasoning']}
        class Critic:
            def complete_json(self, system, request):
                if 'Extract explicit claims' in system:
                    return {'claims': [], 'adjudications': []}
                requests.append(json.loads(request))
                return {'verdict': 'pass', 'grounded': True, 'assignment_fidelity': True, 'o1_style': True}
        action, status = author_complete_action(template=template, prompt='Count observations in or after 2025.',
            delivered=reports, author=Author(), critic=Critic(), max_revisions=0, public_derivation=contract)
        self.assertIsNotNone(action)
        self.assertEqual(status['status'], 'accepted')
        self.assertEqual(len(requests), 2)
        self.assertEqual(requests[0]['public_derivation_to_explain'], contract)
        self.assertEqual(requests[1]['public_derivation_to_explain'], contract)
