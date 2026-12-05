"""Regression cases for Main task prose, public evidence and transport recovery."""
import unittest, json
from copy import deepcopy
from urllib.error import HTTPError
from environment.trajectory_synthesis.main.action.validation import (
    _trusted_main_compile_task_prose, _trusted_main_task_prose_issues, _TRUSTED_MAIN_IDENTIFIER,
)
from environment.trajectory_synthesis.main.action.assignment import proposed_template_action
from environment.trajectory_synthesis.main.action.delegation import author_delegate_action
from environment.trajectory_synthesis.main.action.contract import public_identifier_join
from environment.trajectory_synthesis.main.action.review import complete_main_request, critic_repair_guidance
from environment.trajectory_synthesis.main.reasoning_fidelity import check_reasoning_fidelity

def assignment():
    return {'target_instruction': 'Inspect metric_a (Photographed measurement record). Read available records and return entity_final and date_a with supporting observations.', 'context': '', 'source_ids': ['metric_a'], 'output_fields': ['entity_final', 'date_a'], 'needs_upstream': False, 'model': 'model_1', 'tools': [], 'public_source_descriptions': [{'source_id': 'metric_a', 'title': 'Photographed measurement record'}], 'semantic_contract': {'filters': [], 'steps': []}}
PROMPT = '- metric_a [image]: Photographed measurement record\n- metric_b [audio]: Recorded briefing'

def draft():
    return {'reasoning': 'The available measurement records can be investigated now to support the later comparison.', 'tasks': [{'task_instruction': 'Retrieve the complete named measurement records and return their entity labels and first dates for the later comparison.', 'context': ''}]}

class MainRegression(unittest.TestCase):

    def test_typed_prose_rejects_missing_contract_before_authoring(self):
        a = assignment()
        a.pop("semantic_contract")
        self.assertEqual(_trusted_main_task_prose_issues(
            draft(), [a], prompt=PROMPT),
            ["trusted_main_missing_semantic_contract"])
        class UnexpectedBackend:
            def complete_json(self, *args):
                raise AssertionError("invalid contract reached the backend")
        for naturalize, compiled in ((True, False), (False, True)):
            with self.subTest(naturalize=naturalize, compiled=compiled):
                with self.assertRaisesRegex(ValueError, "trusted_main_missing_semantic_contract"):
                    author_delegate_action(
                        assignments=[a], prompt=PROMPT,
                        author=UnexpectedBackend(), critic=UnexpectedBackend(),
                        trusted_reasoning_only=True, naturalize_assignment_prose=naturalize,
                        compiled_prose_review=compiled,
                    )

    def test_identifier_repair_cannot_expand_public_visibility(self):
        from environment.trajectory_synthesis.main.action.validation import (
            _trusted_main_task_prose_repair_guidance,
        )
        a = assignment()
        a["context"] = "Previously returned result: Dossier-UNOBSERVED123."
        failure = [{
            "stage": "trusted_main_task_prose_guard",
            "errors": ["task_0_invented_visible_identifier"],
        }]
        visible = PROMPT + "\nPreviously returned result: Dossier-VISIBLE123."
        hints = _trusted_main_task_prose_repair_guidance(
            failure, [a], visible_prompt=visible,
        )
        self.assertIn("Dossier-VISIBLE123", " ".join(hints))
        self.assertNotIn("Dossier-UNOBSERVED123", " ".join(hints))
        bad = draft()
        bad["tasks"][0]["context"] = a["context"]
        self.assertIn("task_0_invented_visible_identifier",
                      _trusted_main_task_prose_issues(bad, [a], prompt=visible))

    def test_dispatch_scope_objection_requires_independent_review(self):
        # The critic cannot replace a frozen current-round investigation
        # with a later goal, and a second failure must still reject it.
        a = assignment()
        for second_pass in (True, False):
            with self.subTest(second_pass=second_pass):
                class Author:
                    def complete_json(self, *args):
                        return draft()

                class Critic:
                    def __init__(self):
                        self.calls = 0

                    def complete_json(self, system, payload):
                        self.calls += 1
                        if self.calls == 2 and second_pass:
                            return {'verdict': 'pass', 'grounded': True,
                                    'assignment_fidelity': True, 'o1_style': True}
                        return {'verdict': 'fail', 'grounded': False,
                                'assignment_fidelity': False, 'o1_style': False,
                                'reason': 'Split this task into another round.',
                                'repair_hint': 'Change the output fields.'}

                critic = Critic()
                action, status = author_delegate_action(
                    assignments=[a], prompt=PROMPT, author=Author(), critic=critic,
                    max_revisions=0, trusted_reasoning_only=True,
                    naturalize_assignment_prose=True,
                )
                self.assertEqual(critic.calls, 2)
                self.assertTrue(status['critic_dispatch_scope_rereviewed'])
                self.assertEqual(status['status'], 'accepted' if second_pass else 'failed')
                if second_pass:
                    self.assertEqual(action['params']['tasks'][0]['tools'], a['tools'])
                    self.assertEqual(action['params']['tasks'][0]['model'], a['model'])
                else:
                    self.assertIsNone(action)

    def test_missing_source_compiled_and_reviewed_without_regeneration(self):
        a = assignment()
        calls = []

        class Author:

            def complete_json(self, *args):
                calls.append('author')
                return draft()

        class Critic:

            def complete_json(self, system, payload):
                calls.append('critic')
                q = json.loads(payload)
                self.assertion = q['candidate_task_prose_only'][0]['task_instruction']
                assert 'metric_a (Photographed measurement record)' in self.assertion
                return {'verdict': 'pass', 'grounded': True, 'assignment_fidelity': True, 'o1_style': True}
        action, status = author_delegate_action(assignments=[a], prompt=PROMPT, author=Author(), critic=Critic(), max_revisions=0, trusted_reasoning_only=True, naturalize_assignment_prose=True)
        self.assertIsNotNone(action)
        self.assertEqual(calls, ['author', 'critic'])
        self.assertTrue(status['reviewed'])

    def test_wrong_source_is_not_repaired_by_appending_correct_source(self):
        a = assignment()
        d = draft()
        d['tasks'][0]['task_instruction'] = 'Inspect metric_b and retrieve its complete dated records for the requested entity and date output.'
        c = _trusted_main_compile_task_prose(d, [a], proposed_template_action([a]))
        g = {'reasoning': c['reasoning'], 'tasks': [{k: t[k] for k in ['task_instruction', 'context']} for t in c['params']['tasks']]}
        self.assertIn('task_0_source_scope_unapproved:metric_b', _trusted_main_task_prose_issues(g, [a], prompt=PROMPT))

    def test_historical_source_reference_is_not_new_access(self):
        a = assignment()
        d = draft()
        d['tasks'][0]['task_instruction'] = 'Inspect metric_a using the previously returned metric_b observations as context, and retrieve the dated records.'
        c = _trusted_main_compile_task_prose(d, [a], proposed_template_action([a]))
        g = {'reasoning': c['reasoning'], 'tasks': [{k: t[k] for k in ['task_instruction', 'context']} for t in c['params']['tasks']]}
        self.assertFalse(any(('unapproved' in e for e in _trusted_main_task_prose_issues(g, [a], prompt=PROMPT))))

    def test_field_phrases_are_not_opaque_ids(self):
        for text in ['entity-final records', 'entity-route pairs', 'entity-final-date pairs']:
            self.assertEqual(_TRUSTED_MAIN_IDENTIFIER.findall(text), [])
        self.assertEqual(_TRUSTED_MAIN_IDENTIFIER.findall('ENT-91EC1B63BB3'), ['ENT-91EC1B63BB3'])

    def test_reasoning_repair_with_task_index_still_repairs_reasoning(self):
        c = {'reasoning': 'five from M3/M4', 'params': {'tasks': []}}
        review = {'issues': [{'task_index': 0, 'field': 'reasoning', 'quote': 'five from M3/M4', 'kind': 'unsupported_claim'}]}
        hints = critic_repair_guidance(review, c, [])
        self.assertTrue(any(('Revise reasoning' in h for h in hints)))

    def test_transient_retry_same_call_and_no_auth_retry(self):
        calls = []

        def f():
            calls.append(1)
            if len(calls) == 1:
                raise TimeoutError('timed out')
            return {'verdict': 'pass'}
        self.assertEqual(complete_main_request(f), {'verdict': 'pass'})
        self.assertEqual(len(calls), 2)
        calls = []

        def bad():
            calls.append(1)
            raise HTTPError('x', 401, 'auth', {}, None)
        with self.assertRaises(HTTPError):
            complete_main_request(bad)
        self.assertEqual(len(calls), 1)

    def test_critic_transport_does_not_regenerate_author(self):
        a = assignment()
        counts = {'a': 0, 'c': 0}

        class A:

            def complete_json(self, *args):
                counts['a'] += 1
                return draft()

        class C:

            def complete_json(self, *args):
                counts['c'] += 1
                if counts['c'] == 1:
                    raise TimeoutError('critic timeout')
                return {'verdict': 'pass', 'grounded': True, 'assignment_fidelity': True, 'o1_style': True}
        action, _ = author_delegate_action(assignments=[a], prompt=PROMPT, author=A(), critic=C(), max_revisions=0, trusted_reasoning_only=True, naturalize_assignment_prose=True)
        self.assertIsNotNone(action)
        self.assertEqual(counts, {'a': 1, 'c': 2})

    def test_future_purpose_vs_current_return(self):
        contract = {'public': {'current_round_task_count': 1, 'current_round_tasks': [{'output_fields': ['metric_a'], 'source_ids': ['metric_a']}], 'observed_identifier_set_relations': []}, 'private_limits': {'has_later_delegation': True}}
        for text in ['The first measurement will later be compared with the second measurement.', 'This task returns metric_a needed for the later comparison with metric_b.']:
            self.assertNotIn('reasoning_current_output_field_mismatch', check_reasoning_fidelity(text, contract))
        self.assertIn('reasoning_current_output_field_mismatch', check_reasoning_fidelity('This round will return metric_a and metric_b.', contract))

    def test_three_public_json_sets_no_oracle(self):
        target = {'depends_on': ['a', 'b', 'c'], 'external_inputs': ['a', 'b', 'c'], 'operator_chain': [{'id': 'ab', 'op': 'join', 'left_on': 'case_id', 'right_on': 'case_id', 'inputs': ['a', 'b']}, {'id': 'abc', 'op': 'join', 'left_on': 'case_id', 'right_on': 'case_id', 'inputs': ['ab', 'c']}]}
        delivered = {k: {'finish_result': {'result': json.dumps([{'values': {'case_id': x}, 'source_fact_refs': []} for x in vals])}} for k, vals in {'a': ['Dossier-a', 'Dossier-b'], 'b': ['Dossier-a', 'Dossier-c'], 'c': ['Dossier-a', 'Dossier-d']}.items()}
        self.assertEqual(public_identifier_join(target, delivered)['shared_identifiers'], ['Dossier-a'])
        target['operator_chain'].pop()
        self.assertIsNone(public_identifier_join(target, delivered))

    def test_wrong_condition_not_overwritten(self):
        a = assignment()
        a['semantic_contract'] = {'filters': [{'step': 1, 'field': 'event_year', 'value': 2025}], 'steps': [{'step': 1, 'instruction': 'Keep event_year at least 2025.'}]}
        d = draft()
        d['tasks'][0]['task_instruction'] = 'Inspect metric_a and retain only records with event_year at least 2024; return entity_final and date_a.'
        c = _trusted_main_compile_task_prose(d, [a], proposed_template_action([a]))
        self.assertNotIn('2025', c['params']['tasks'][0]['task_instruction'])
        g = {'reasoning': c['reasoning'], 'tasks': [{k: t[k] for k in ['task_instruction', 'context']} for t in c['params']['tasks']]}
        self.assertIn('task_0_condition_missing:1', _trusted_main_task_prose_issues(g, [a], prompt=PROMPT))

    def test_invented_identifier_remains_rejected_and_long_context_allowed(self):
        a = assignment()
        d = draft()
        d['tasks'][0]['context'] = 'Known evidence. ' * 500
        self.assertFalse(any(('authored_context_invalid' in e for e in _trusted_main_task_prose_issues(d, [a], prompt=PROMPT + ' metric_a'))))
        d['reasoning'] = 'The known entity is ENT-DEADBEEF1234.'
        self.assertIn('trusted_main_reasoning_invented_visible_identifier', _trusted_main_task_prose_issues(d, [a], prompt=PROMPT))

    def test_lookup_output_qualifier_is_an_input_not_an_extra_output(self):
        contract = {'public': {'current_round_task_count': 1, 'current_round_tasks': [{'output_fields': ['project_id'], 'source_ids': ['entity_index']}], 'observed_identifier_set_relations': []}, 'private_limits': {'has_later_delegation': True}}
        text = 'This lookup will provide the project_id associated with the confirmed case_id, which is the necessary key to proceed with the final administrative area analysis and ratio calculation requested in the main question.'
        self.assertEqual(check_reasoning_fidelity(text, contract), [])
        self.assertIn('reasoning_current_output_field_mismatch', check_reasoning_fidelity('This lookup will provide the case_id associated with the confirmed project_id.', contract))

    def test_public_join_misreview_gets_independent_review_not_auto_accept(self):
        a = assignment()
        a['semantic_contract']['observed_identifier_join'] = {'input_identifier_sets': [['Dossier-AA', 'Dossier-BB'], ['Dossier-BB', 'Dossier-CC']], 'shared_identifiers': ['Dossier-BB']}
        calls = []

        class A:

            def complete_json(self, *args):
                return draft()

        class C:

            def complete_json(self, system, payload):
                calls.append(system)
                return {'verdict': 'fail', 'grounded': False, 'assignment_fidelity': False, 'reason': 'The intersection shares two identifiers.', 'issues': []}
        contract = {'public': {'observed_identifier_set_relations': []}, 'private_limits': {}}
        from unittest.mock import patch
        with patch('environment.trajectory_synthesis.main.reasoning_fidelity.check_reasoning_fidelity', return_value=[]):
            action, meta = author_delegate_action(assignments=[a], prompt=PROMPT, author=A(), critic=C(), max_revisions=0, trusted_reasoning_only=True, naturalize_assignment_prose=True, round_evidence_contract=contract)
        self.assertIsNone(action)
        self.assertEqual(len(calls), 2)
        self.assertIn('SECOND INDEPENDENT REVIEW', calls[1])

    def test_omitted_condition_is_compiled_before_guard(self):
        a = assignment()
        a['semantic_contract'] = {'filters': [{'step': 1, 'field': 'event_year', 'value': 2025}], 'steps': [{'step': 1, 'instruction': 'In the event ledger, keep event_year at least 2025.'}]}
        d = draft()
        c = _trusted_main_compile_task_prose(d, [a], proposed_template_action([a]))
        self.assertIn('event_year at least 2025', c['params']['tasks'][0]['task_instruction'])
        g = {'reasoning': c['reasoning'], 'tasks': [{k: t[k] for k in ['task_instruction', 'context']} for t in c['params']['tasks']]}
        self.assertEqual(_trusted_main_task_prose_issues(g, [a], prompt=PROMPT), [])

    def test_repeated_transport_failure_is_bounded(self):
        calls = []
        def unavailable():
            calls.append(1)
            raise TimeoutError("backend unavailable")
        with self.assertRaises(TimeoutError):
            complete_main_request(unavailable)
        self.assertEqual(len(calls), 2)

    def test_source_free_calculation_can_name_already_returned_records(self):
        a = assignment()
        a.update(source_ids=[], output_fields=['answer'], needs_upstream=True,
                 target_instruction='Use the previously returned measurement records. Calculate the midpoint and return answer.',
                 context='Previously returned metric_a and metric_b records contain the two dates.',
                 public_source_descriptions=[])
        d = {'reasoning': 'The returned measurements allow the midpoint to be calculated.',
             'tasks': [{'task_instruction': 'Inspect metric_a and metric_b records for the previously identified entity. Calculate their midpoint date and return answer.', 'context': a['context']}]}
        self.assertEqual(_trusted_main_task_prose_issues(d, [a], prompt=PROMPT), [])
