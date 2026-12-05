"""Goal support, joint uncertainty and action-state regression tests."""
from copy import deepcopy
import json
import unittest
from environment.tests.evidence_intervention.test_public_goal import fixture
from environment.evidence_semantics.policy import MainCapabilityPolicy
from environment.evidence_semantics.support import solve_public_goal, validate_public_goal, assess_typed_completion
from environment.evidence_semantics.decision import analyze_decision
from environment.evidence_intervention.rewards.decision_reward_state import (
    capture_context, completion_proof_digest, completion_context_matches, is_private_reward_snapshot,
)
from environment.evidence_intervention.state_machine import ExecutionState, Attempt
from environment.task_construction.execution.program_ir import Relation
from environment.evidence_semantics.public_records import parse_goal_rows
from environment.evidence_semantics.report_surface import render_records
from environment.evidence_intervention.rewards.orchestration_reward import score_decision, _legal_optima


def received_state(a=38, b=266):
    scene, reports = fixture()
    scene.update(task_id='Q', question='Which source count is higher, the first or second?',
                 world={'sources': {}})
    for task in scene['macro_graph']['tasks']:
        task.setdefault('depends_on', [])
        task.setdefault('operator_chain', [])
        task.setdefault('source_ids', [])
    for tid, value in [('a', a), ('b', b)]:
        reports[tid]['finish_result']['result'] = 'Ravenfield Province: ' + str(value)
        scene['task_feedback'][0 if tid == 'a' else 1]['workproduct'][0]['values']['metric_' + tid] = value
    state = ExecutionState(scene, {})
    for tid, report in reports.items():
        fields = state.tasks[tid]['outputs']['typed_relation']
        rows = parse_goal_rows(report, fields)
        product = Relation(tuple(fields), tuple({'values': r, 'support': ()} for r in rows))
        attempt = Attempt(tid, 1, 'done', product, tuple(fields), {},
                          {'status': 'done', 'available_fields': fields})
        state.current[tid] = attempt
        state.attempts[tid].append(attempt)
        state.set_public_report(tid, report, round_number=1)
    return state


def conflict(state, tid, alternate):
    state.tasks[tid]['source_ids'] = ['src']
    values = dict(state.current[tid].product.rows[0]['values'])
    state.set_public_report(tid, {'finish_result': {
        'status': 'done', 'result': render_records([
            {'values': values, 'source_fact_refs': ['src:F001']}]),
        'summary': 'Record 1: metric_' + tid + ' = "' + str(alternate) + '".'},
        'trace_summary': 'The requested record was retrieved.'}, round_number=2)


class DecisionContextTests(unittest.TestCase):
    def test_terminal_named_lookup_result_is_publicly_parsed(self):
        from environment.evidence_semantics.support import terminal_rows

        scene, _ = fixture()
        task = scene["macro_graph"]["tasks"][-1]
        task["operator_chain"] = [{"op": "lookup_by_key"}, {"op": "project"}]
        output = scene["problem_spec"]["macro_plan"]["goal_spec"]["output_spec"]
        output["bindings"] = {"answer": "entity"}
        scene["gold_answer"] = [{"answer": "Hidden Other County"}]
        report = {"finish_result": {"status": "done", "result": "Lakehurst County"}}
        self.assertEqual(terminal_rows(scene, report), [{"answer": "Lakehurst County"}])
        for bad in ("Unknown County", "Lakehurst County or Riverton County",
                    "The answer might be Lakehurst County.", ""):
            report["finish_result"]["result"] = bad
            self.assertIsNone(terminal_rows(scene, report))
        report["finish_result"]["result"] = "Lakehurst County"
        report["finish_result"]["status"] = "partial"
        self.assertIsNone(terminal_rows(scene, report))
        report["finish_result"]["status"] = "done"
        output["bindings"] = {"answer": "higher_source"}
        self.assertIsNone(terminal_rows(scene, report))
        output["bindings"] = {"answer": "entity"}
        output["kind"] = "single_number"
        self.assertIsNone(terminal_rows(scene, report))

    def test_completion_contract_exposes_public_alternatives_only(self):
        from environment.evidence_semantics.completion_contract import public_completion_contract

        proof = {"completion_supported": True, "expected": [{"answer": "second"}],
                 "relation": "compare", "public_operands": {"work_a": [{"metric": 4}]},
                 "public_hypothesis_operands": [{"work_a": [{"metric": 4}]},
                                                {"work_a": [{"metric": 8}]}],
                 "hypotheses": [{"bindings": [{"field": "metric", "subject": "A",
                                             "observed_values": [4, 8]}]}],
                 "gold_answer": "private"}
        contract = public_completion_contract(proof)
        self.assertEqual(contract["received_operand_groups"], [[[{"metric": 4}]], [[{"metric": 8}]]])
        self.assertNotIn("gold_answer", contract)
        self.assertNotIn("work_a", str(contract))
        proof["public_hypothesis_operands"][0]["work_a"][0]["metric"] = 99
        self.assertEqual(contract["received_operand_groups"][0], [[{"metric": 4}]])


    def test_public_derivation_does_not_read_gold_or_hidden_operands(self):
        state = received_state()
        proof = solve_public_goal(state.scene, state.public_reports)
        self.assertTrue(validate_public_goal(state.scene, proof))
        changed = deepcopy(state.scene)
        changed['gold_answer'] = [{'answer': 'first'}]
        changed['task_feedback'][0]['workproduct'][0]['values']['metric_a'] = 9999
        self.assertEqual(proof, solve_public_goal(changed, state.public_reports))
        self.assertFalse(validate_public_goal(changed, proof))
        del state.public_reports['b']
        self.assertFalse(solve_public_goal(state.scene, state.public_reports)['completion_supported'])

    def test_completion_without_registering_a_terminal(self):
        state = received_state()
        before = deepcopy(state.audit())
        context = analyze_decision(state)
        self.assertEqual(context.completion['derived_answer'], 'second')
        self.assertEqual(context.repairs + context.ready, [])
        self.assertNotIn('t', state.current)
        self.assertEqual(state.audit(), before)
        snapshot = capture_context(state, context, round_number=2, max_parallel_tasks=4,
                                   catalog={}, model_alias='model_1')
        self.assertTrue(snapshot['scorable'])
        self.assertEqual(snapshot['actionable'], [])
        self.assertEqual(score_decision({'action': 'complete', 'params': {'answer': 'second'}},
                                        snapshot)['reward'], 1.0)
        self.assertFalse(score_decision({'action': 'complete', 'params': {'answer': 'first'}},
                                         snapshot)['valid'])

    def test_reward_completion_proof_is_stored_once_and_bound(self):
        state = received_state()
        context = analyze_decision(state)
        snapshot = capture_context(state, context, round_number=2,
                                   max_parallel_tasks=4, catalog={}, model_alias="model_1")
        self.assertTrue(snapshot["can_complete"])
        self.assertNotIn("completion", snapshot["decision_context"])
        self.assertNotIn("eligible_task_count", snapshot)
        self.assertNotIn("decision_semantics_version", snapshot)
        self.assertEqual(snapshot["decision_context"]["completion_sha256"],
                         completion_proof_digest(snapshot["goal_assessment"]))
        self.assertTrue(completion_context_matches(snapshot))
        self.assertTrue(is_private_reward_snapshot(snapshot, 2))
        # The digest is invariant to JSON object key ordering, not array order.
        reordered = dict(reversed(list(snapshot["goal_assessment"].items())))
        self.assertEqual(completion_proof_digest(reordered),
                         snapshot["decision_context"]["completion_sha256"])
        changed = deepcopy(snapshot)
        changed["goal_assessment"]["derived_answer"] = "first"
        self.assertFalse(completion_context_matches(changed))
        self.assertFalse(is_private_reward_snapshot(changed, 2))
        with self.assertRaisesRegex(ValueError, "completion"):
            score_decision({"action": "complete", "params": {"answer": "second"}}, changed)
        changed_answer = deepcopy(snapshot)
        changed_answer["expected_completion_answer"] = "first"
        self.assertFalse(completion_context_matches(changed_answer))
        self.assertFalse(is_private_reward_snapshot(changed_answer, 2))
        legacy = deepcopy(snapshot)
        legacy["decision_context"]["completion"] = legacy["goal_assessment"]
        self.assertFalse(completion_context_matches(legacy))
        missing = deepcopy(snapshot)
        missing["decision_context"].pop("completion_sha256")
        self.assertFalse(is_private_reward_snapshot(missing, 2))

    def test_reward_snapshot_is_json_native_without_changing_runtime_conflicts(self):
        state = received_state()
        context = analyze_decision(state)
        pair = (("work_M4", "work_M5"), "route:example", "entity_0", "same_record")
        history = ("work_M4", "work_M5", "route:example", "entity_0", "same_record")
        context.conflicts = [{"claim_pair_key": pair}, {"history_pair_key": history}]
        before = deepcopy(context.conflicts)
        snapshot = capture_context(state, context, round_number=2,
                                   max_parallel_tasks=4, catalog={}, model_alias="model_1")
        self.assertEqual(snapshot, json.loads(json.dumps(snapshot)))
        self.assertEqual(snapshot["decision_context"]["conflicts"],
                         [{"claim_pair_key": [["work_M4", "work_M5"], "route:example",
                                               "entity_0", "same_record"]},
                          {"history_pair_key": list(history)}])
        self.assertEqual(context.conflicts, before)
        # The exact JSON representation remains sensitive to real changes.
        changed = deepcopy(snapshot)
        changed["decision_context"]["conflicts"][0]["claim_pair_key"][0].reverse()
        self.assertNotEqual(snapshot, changed)
        changed = deepcopy(snapshot)
        changed["decision_context"]["conflicts"][0]["claim_pair_key"][2] = "entity_1"
        self.assertNotEqual(snapshot, changed)

    def test_typed_decision_requires_received_evidence(self):
        state = received_state()
        self.assertEqual(analyze_decision(state).completion["derived_answer"], "second")
        state.public_reports.pop("b")
        self.assertIsNone(analyze_decision(state).completion)

    def test_actual_terminal_delivery_can_satisfy_goal_without_local_capability(self):
        state = received_state()
        policy = MainCapabilityPolicy(allow_local_derivation=False)
        self.assertEqual(policy.as_dict(), {
            "allow_local_derivation": False, "max_hypotheses": 16,
            "max_operators": 32, "max_input_rows": 512,
            "max_intermediate_rows": 4096,
        })
        self.assertIsNone(assess_typed_completion(state, state.scheduling_state(), policy=policy))
        rows = [{"answer": "second"}]
        state.scene["task_feedback"].append({"task_id": "t",
                                             "workproduct": [{"values": rows[0]}]})
        product = Relation(("answer",), ({"values": rows[0], "support": ()},))
        attempt = Attempt("t", 1, "done", product, ("answer",), {"a": 1, "b": 1},
                          {"status": "done", "available_fields": ["answer"]})
        state.current["t"] = attempt
        state.attempts["t"].append(attempt)
        state.set_public_report("t", {"finish_result": {"status": "done",
                                "result": "second", "summary": "The second source is higher."}},
                                round_number=2)
        proof = assess_typed_completion(state, state.scheduling_state(), policy=policy)
        self.assertEqual(proof["completion_route"], "delivered_terminal")
        self.assertEqual(proof["public_operands"], {"t": rows})
        self.assertTrue(validate_public_goal(state.scene, proof))
        state.public_reports["t"]["finish_result"]["result"] = "An unspecified answer."
        self.assertIsNone(assess_typed_completion(state, state.scheduling_state(), policy=policy))

    def test_failed_delivery_does_not_make_sufficient_operands_disappear(self):
        state = received_state()
        attempt = Attempt('t', 1, 'missing', None, (), {'a': 1, 'b': 1},
                          {'status': 'missing', 'available_fields': []})
        state.current['t'] = attempt
        state.attempts['t'].append(attempt)
        state.set_public_report('t', {'finish_result': None}, round_number=2)
        context = analyze_decision(state)
        self.assertTrue(context.completion['missing_terminal_delivery'])
        self.assertEqual(context.completion['bypassed_repairs'], ['t'])
        self.assertEqual(attempt.status, 'missing')
        self.assertIsNone(attempt.product)

    def test_process_obligations_and_capability_are_mandatory(self):
        state = received_state()
        state.scene['problem_spec']['macro_plan']['process_obligations'] = [
            {'kind': 'required_delivery', 'task_id': 't'}]
        self.assertIsNone(analyze_decision(state).completion)
        state.scene['problem_spec']['macro_plan'].pop('process_obligations')
        self.assertIsNone(assess_typed_completion(state, state.scheduling_state(),
            policy=MainCapabilityPolicy(allow_local_derivation=False)))
        self.assertFalse(solve_public_goal(state.scene, state.public_reports,
            policy=MainCapabilityPolicy(max_operators=1))['completion_supported'])

    def test_fulfilled_process_does_not_block_an_independent_invariant_dispute(self):
        state = received_state(4, 10)
        state.scene["problem_spec"]["macro_plan"]["process_obligations"] = [
            {"kind": "required_delivery", "task_id": "b"}]
        conflict(state, "a", 8)
        self.assertIsNotNone(analyze_decision(state).completion)
        # The same dispute on a mandatory report cannot be bypassed.
        state.scene["problem_spec"]["macro_plan"]["process_obligations"] = [
            {"kind": "required_delivery", "task_id": "a"}]
        self.assertIsNone(analyze_decision(state).completion)

    def test_invalid_process_contract_is_not_silently_ignored(self):
        state = received_state()
        plan = state.scene["problem_spec"]["macro_plan"]
        for obligations in (None, {}, [None], [{"kind": "other", "task_id": "a"}],
                [{"kind": "required_delivery", "task_id": "missing"}],
                [{"kind": "required_delivery", "task_id": "a"}] * 2):
            with self.subTest(obligations=obligations):
                plan["process_obligations"] = obligations
                with self.assertRaisesRegex(ValueError, "unsupported_process_obligation"):
                    analyze_decision(state)

    def test_joint_disputes_cannot_be_released_one_field_at_a_time(self):
        state = received_state(4, 10)
        conflict(state, 'a', 8)
        # 4 and 8 are both below the other publicly returned count, 10.
        self.assertIsNotNone(analyze_decision(state).completion)
        conflict(state, 'b', 6)
        # Each individual change preserves the clean answer; jointly 8 > 6.
        context = analyze_decision(state)
        self.assertIsNone(context.completion)
        self.assertTrue(context.repairs)
        self.assertEqual(state.current['a'].status, 'done')
        self.assertEqual(state.current['b'].status, 'done')

    def test_conflict_diagnostics_do_not_rewrite_execution(self):
        state = received_state(4, 10)
        conflict(state, 'a', 12)
        before = deepcopy(state.current['a'])
        context = analyze_decision(state)
        self.assertIsNone(context.completion)
        self.assertIn('a', context.repairs)
        self.assertEqual(state.current['a'], before)
        self.assertTrue(state.evidence_disputed('a'))
        self.assertEqual(context.as_dict(), analyze_decision(state).as_dict())

    def test_obligation_coverage_deduplicates_equivalent_requests(self):
        options = [{'task_id': tid, 'descendants': [], 'evidence_units': ['goal::metric'],
                    'priority': 1.0} for tid in ('a', 'b')]
        self.assertEqual(_legal_optima(options, 2)[0], 1)
        self.assertEqual(_legal_optima(options, 2)[2], 1)

    def test_unsupported_or_missing_operands_do_not_become_repair_labels_by_default(self):
        state = received_state()
        state.public_reports['b']['finish_result']['result'] = 'An unspecified number.'
        context = analyze_decision(state)
        self.assertIsNone(context.completion)
        self.assertIn('parse', context.diagnostics['goal_support_status'])

    def test_teacher_repair_preference_does_not_define_counterfactual_effect(self):
        from environment.tests.evidence_intervention import test_goal_partition
        from environment.evidence_intervention.inspection.decision_impact import decision_impact
        clean, branch, audit = test_goal_partition.GoalPartitionTests().fixture()
        snapshot = audit['decision_reward_states'][0]
        snapshot['actionable'][0].update(kind='repair', operation='verify_conflicting_evidence')
        snapshot['decision_context'] = {'schema': 'maestro.evidence_semantics.v2', 'completion_sha256': None}
        self.assertEqual(decision_impact(clean, branch, audit), 'unclassified')

    def test_completion_proof_cannot_be_copied_to_an_unrelated_anomaly(self):
        from environment.evidence_semantics.support import completion_covers_witnesses
        state = received_state()
        proof = analyze_decision(state).completion
        proof['bypassed_repairs'] = ['t']
        self.assertTrue(completion_covers_witnesses(proof, [{'task_id': 't'}], []))
        self.assertFalse(completion_covers_witnesses(proof, [{'task_id': 'unrelated'}], []))
        proof.pop('public_operands')
        self.assertFalse(completion_covers_witnesses(proof, [{'task_id': 't'}], []))

    def test_process_obligation_outside_value_graph_is_still_actionable(self):
        state = received_state()
        extra = deepcopy(state.tasks['a'])
        extra['task_id'] = 'verify'
        state.tasks['verify'] = extra
        state.attempts['verify'] = []
        state.scene['macro_graph']['tasks'].append(extra)
        state.scene['problem_spec']['macro_plan']['process_obligations'] = [
            {'kind': 'required_delivery', 'task_id': 'verify'}]
        context = analyze_decision(state)
        self.assertIsNone(context.completion)
        self.assertIn('verify', context.ready)

    def test_final_report_context_reclassifies_but_never_invents_a_witness(self):
        from unittest.mock import patch
        from environment.evidence_intervention.decision_reward_replay import refresh_received_decision

        # Use the current typed comparison goal and an incorrect delivered
        # terminal calculation. The test isolates witness reclassification,
        # not the report inspector (whose recognition is tested separately).
        state = received_state()
        state.scene["macro_graph"]["reference_waves"] = [["a", "b"], ["t"]]
        wrong = Relation(("answer",), ({"values": {"answer": "first"}, "support": ()},))
        attempt = Attempt("t", 1, "disputed", wrong, ("answer",), {"a": 1, "b": 1},
                          {"status": "done", "available_fields": ["answer"]})
        state.current["t"] = attempt
        state.attempts["t"].append(attempt)
        state.set_public_report("t", {"finish_result": {"status": "done",
                                "result": "first", "summary": "The first source has the higher count."}},
                                round_number=2)
        self.assertEqual(analyze_decision(state).completion["derived_answer"], "second")
        state.observable_issues = lambda: [{'task_id': 't', 'kind': 'arithmetic_inconsistency',
            'issue_type': 'II3', 'reported_round': 2, 'evidence': 'Returned comparison disagrees.'}]
        episode = {'task_id': 'Q', 'format': 'maestro_untrusted_single_turn.v1',
                   'branch_round': 3, 'trajectory': [
                       {'attempt': 1, 'action': 'delegate_task', 'result': {'subtask_results':
                           [state.public_reports['a'], state.public_reports['b']]}},
                       {'attempt': 2, 'action': 'delegate_task', 'result': {'subtask_results':
                           [state.public_reports['t']]}},
                       {'attempt': 3, 'action': 'complete', 'params': {'answer': 'second'}, 'result': {}}]}
        audit = {'branch_round': 3, 'decision_unit': 'single_turn', 'runtime': {},
                 'decision_audit': [{'round': 3, 'decision_kind': 'complete', 'task_ids': []}],
                 'observable_issue_snapshots': [{'decision_round': 3, 'issues': [
                     {'task_id': 't', 'kind': 'intra_report_conflict', 'issue_type': 'I2',
                      'reported_round': 2}]}]}
        before = deepcopy(audit)
        module = 'environment.evidence_intervention.decision_reward_replay'
        with patch(module + '.ExecutionState', return_value=state), patch(module + '._rehydrate'), \
                patch(module + '.source_catalog', return_value={}):
            final = refresh_received_decision(state.scene, episode, audit, model_alias='model_1')
            self.assertEqual(final['pre_review_realization']['scenario_id'], 'I2')
            self.assertEqual(final['selected_realization']['scenario_id'], 'II3')
            self.assertEqual(final['decision_reward_states'][0]['expected_completion_answer'], 'second')
            self.assertEqual(audit, before)
            state.observable_issues = lambda: []
            with self.assertRaisesRegex(ValueError, 'lost_public_witness'):
                refresh_received_decision(state.scene, episode, audit, model_alias='model_1')
            self.assertEqual(audit, before)

    def test_large_operand_tables_use_a_bounded_public_completion_template(self):
        from environment.evidence_semantics.completion_contract import completion_template
        from environment.trajectory_synthesis.main.action.validation import completion_issues
        state = received_state()
        rows = [{'values': {'entity_final': 'Ravenfield Province', 'metric_a': 38},
                 'source_fact_refs': ['src:F001']}]
        rows.extend({'values': {'entity_final': 'Other Province ' + str(i), 'metric_a': i},
                     'source_fact_refs': ['src:F' + str(i + 2)]} for i in range(100))
        state.public_reports['a']['finish_result']['result'] = render_records(rows)
        proof = solve_public_goal(state.scene, state.public_reports)
        self.assertTrue(proof['completion_supported'])
        assessment = {**proof, 'basis': 'public_goal_support', 'derived_answer': 'second'}
        action = completion_template(assessment, state.public_reports)
        self.assertGreater(len(state.public_reports['a']['finish_result']['result']), 1600)
        self.assertEqual(completion_issues(action, expected_answer='second',
                                          delivered=state.public_reports), [])

if __name__ == '__main__':
    unittest.main()


class SpecialistExecutionTests(unittest.TestCase):
    def test_all_registered_tools_require_actual_terminal_delivery(self):
        from environment.evidence_semantics.policy import permits_local_completion
        from environment.task_construction.execution.evidence_tools import registered_o1_tool_names
        from environment.trajectory_synthesis.subagent.report.author import requires_cited_result
        for tool in registered_o1_tool_names():
            with self.subTest(tool=tool):
                state = received_state()
                state.tasks["t"]["required_tools"] = [tool]
                self.assertFalse(permits_local_completion(state.scene))
                self.assertTrue(requires_cited_result(state.tasks["t"], is_terminal=True))
                # Even a fully replayable answer does not certify execution.
                self.assertTrue(solve_public_goal(state.scene, state.public_reports)["completion_supported"])
                context = analyze_decision(state)
                self.assertIsNone(context.completion)
                self.assertIn("t", context.ready)
                self.assertEqual(context.diagnostics["required_specialist_tools"], [tool])
                self.assertEqual(context.diagnostics["goal_support_status"], "specialist_delivery_required")
        state = received_state()
        self.assertTrue(permits_local_completion(state.scene))
        self.assertIsNotNone(analyze_decision(state).completion)
        self.assertFalse(requires_cited_result(state.tasks["t"], is_terminal=True))

    def test_specialist_result_must_arrive_and_agree_with_public_operands(self):
        state = received_state()
        state.tasks["t"]["required_tools"] = ["ExecuteCodeAction"]
        state.scene["task_feedback"].append({"task_id": "t",
            "workproduct": [{"values": {"answer": "second"}}]})
        product = Relation(("answer",), ({"values": {"answer": "second"}, "support": ()},))
        attempt = Attempt("t", 1, "done", product, ("answer",), {"a": 1, "b": 1},
                          {"status": "done", "available_fields": ["answer"]})
        state.current["t"] = attempt
        state.attempts["t"].append(attempt)
        report = {"finish_result": {"status": "done",
                  "result": "second", "summary": "The second source is higher."}}
        state.set_public_report("t", report, round_number=2)
        proof = analyze_decision(state).completion
        self.assertIsNotNone(proof)
        self.assertEqual(proof["completion_route"], "delivered_terminal")
        self.assertTrue(validate_public_goal(state.scene, proof))
        state.public_reports["t"]["finish_result"]["result"] = "first"
        self.assertIsNone(analyze_decision(state).completion)
        state.public_reports["t"]["finish_result"] = None
        self.assertIsNone(analyze_decision(state).completion)

    def test_joint_invariance_cannot_bypass_specialist_execution(self):
        state = received_state(4, 10)
        state.tasks["t"]["required_tools"] = ["ExecuteCodeAction"]
        conflict(state, "a", 8)
        self.assertIsNone(analyze_decision(state).completion)
