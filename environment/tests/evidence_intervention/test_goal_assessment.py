"""Goal completion must follow public operands, not a successful guess."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from environment.tests.evidence_intervention.test_joint_evidence import task
from environment.tests.evidence_intervention.test_intervention_decisions import journal, trial
from environment.tests.evidence_intervention.test_decision_context import received_state
from environment.evidence_intervention.inspection.goal_assessment import completion_template
from environment.evidence_intervention.scenario.single_turn_selection import select_single_turn_candidates
from environment.evidence_intervention.decision_reward_replay import replay_reward_states
from environment.evidence_semantics.decision import analyze_decision
from environment.evidence_intervention.rewards.decision_reward_state import capture_context
from environment.evidence_semantics.support import assess_completion, validate_public_goal
from environment.evidence_intervention.state_machine import Attempt


def missing_terminal_state():
    state = received_state()
    state.scene["macro_graph"]["reference_waves"] = [["a", "b"], ["t"]]
    attempt = Attempt("t", 1, "missing", None, (), {"a": 1, "b": 1},
                      {"status": "missing", "available_fields": []})
    state.current["t"] = attempt
    state.attempts["t"].append(attempt)
    state.set_public_report("t", {"finish_result": None}, round_number=2)
    return state


class GoalAssessmentTests(unittest.TestCase):
    def test_retired_goal_contract_cannot_supply_completion(self):
        state = received_state()
        state.scene["problem_spec"]["macro_plan"].pop("goal_spec")
        diagnostics = {}
        self.assertIsNone(assess_completion(state, state.scheduling_state(),
                                            diagnostics=diagnostics))
        self.assertEqual(diagnostics["goal_support_status"], "typed_goal_required")

    def test_public_operands_support_completion_without_repairing_product(self):
        state = missing_terminal_state()
        before = deepcopy(state.public_reports)
        context = analyze_decision(state)
        proof = context.completion
        self.assertIsNotNone(proof)
        self.assertEqual(proof["derived_answer"], "second")
        self.assertEqual(proof["bypassed_repairs"], ["t"])
        self.assertTrue(proof["missing_terminal_delivery"])
        action = completion_template(proof, state.public_reports)
        self.assertEqual(action["params"], {"answer": "second"})
        self.assertIn("did not return a result", action["reasoning"])
        snapshot = capture_context(state, context, round_number=3,
                                   max_parallel_tasks=4, catalog={}, model_alias="model_1")
        self.assertTrue(snapshot["scorable"])
        self.assertEqual(snapshot["actionable"], [])
        self.assertEqual(snapshot["completed_task_ids"], ["a", "b"])
        self.assertEqual(snapshot["expected_completion_answer"], "second")
        self.assertEqual(state.public_reports, before)
        self.assertIsNone(state.current["t"].product)

    def test_missing_operand_process_obligation_and_conflict_fail_closed(self):
        for change in ("missing_operand", "ambiguous_operand", "mandatory_delivery", "conflict"):
            with self.subTest(change=change):
                state = missing_terminal_state()
                scheduling = state.scheduling_state()
                if change == "missing_operand":
                    state.public_reports.pop("b")
                elif change == "ambiguous_operand":
                    state.public_reports["b"]["finish_result"]["result"] = "Possibly 266"
                elif change == "mandatory_delivery":
                    state.scene["problem_spec"]["macro_plan"]["process_obligations"] = [
                        {"kind": "required_delivery", "task_id": "t"}]
                else:
                    state.active_public_conflicts = lambda: [{"compared_parent_tasks": ["a", "b"]}]
                self.assertIsNone(assess_completion(state, scheduling))

    def test_private_answer_is_only_an_admission_veto(self):
        state = missing_terminal_state()
        proof = analyze_decision(state).completion
        self.assertTrue(validate_public_goal(state.scene, proof))
        state.scene["gold_answer"] = [{"answer": "first"}]
        self.assertEqual(analyze_decision(state).completion, proof)
        self.assertFalse(validate_public_goal(state.scene, proof))

    def test_selector_requires_completion_proof_and_no_future_return(self):
        proof = analyze_decision(missing_terminal_state()).completion
        self.assertIsNotNone(proof)
        candidate = journal("Earlier and later values disagree")
        audit = candidate["private_audit"]
        audit["evidence_plan"] = []
        audit["decision_reward_states"] = [{
            "scorable": True, "can_complete": True, "expected_completion_answer": "second",
            "actionable": [], "max_parallel_tasks": 4, "goal_assessment": proof,
        }]
        candidate["episode"]["trajectory"][0] = {
            "attempt": 2, "action": "complete", "params": {"answer": "second"}, "result": {},
        }
        invalid = deepcopy(candidate)
        invalid["episode"]["trajectory"][0]["params"]["answer"] = "first"
        fake_future = deepcopy(candidate)
        fake_future["episode"]["trajectory"][0]["result"] = {"pending": True}
        absent = deepcopy(candidate)
        absent["private_audit"]["decision_reward_states"][0].pop("goal_assessment")
        selected, rows, stats = select_single_turn_candidates(
            [trial(i) for i in range(4)], [candidate, invalid, fake_future, absent],
            target_main_turns=4, max_selected_per_round=None, seed=17)
        self.assertEqual(selected, {0})
        self.assertEqual(rows[0]["coordination_pattern"], "completion")
        self.assertEqual(stats["selected_action_types"], {"complete": 1})

    def test_replay_rechecks_final_answer_and_support(self):
        state = missing_terminal_state()
        episode = {"task_id": "Q", "format": "maestro_untrusted_single_turn.v1",
                   "branch_round": 3, "trajectory": [
                       {"attempt": 1, "action": "delegate_task",
                        "result": {"subtask_results": [state.public_reports["a"],
                                                       state.public_reports["b"]]}},
                       {"attempt": 2, "action": "delegate_task",
                        "result": {"subtask_results": [state.public_reports["t"]]}},
                       {"attempt": 3, "action": "complete",
                        "params": {"answer": "second"}, "result": {}},
                   ]}
        audit = {"branch_round": 3, "decision_unit": "single_turn",
                 "decision_audit": [{"round": 3, "decision_kind": "complete", "task_ids": []}]}
        module = "environment.evidence_intervention.decision_reward_replay"
        with patch(module + ".ExecutionState", return_value=state), \
                patch(module + "._rehydrate"), patch(module + ".source_catalog", return_value={}):
            witness = {}
            states = replay_reward_states(state.scene, episode, audit, witness_audit=witness)
            self.assertEqual(states[0]["expected_completion_answer"], "second")
            self.assertEqual(witness["replayed_requests"], [])
            bad = deepcopy(episode)
            bad["trajectory"][-1]["params"]["answer"] = "first"
            with self.assertRaisesRegex(ValueError, "completion_not_publicly_supported"):
                replay_reward_states(state.scene, bad, audit)
            state.public_reports["b"]["finish_result"]["result"] = "Possibly 266"
            with self.assertRaisesRegex(ValueError, "completion_not_publicly_supported"):
                replay_reward_states(state.scene, episode, audit)


class FieldOmissionImpactTests(unittest.TestCase):
    def state(self, *, missing="description"):
        from environment.evidence_intervention.state_machine import ExecutionState, Attempt, deterministic_report
        from environment.task_construction.execution.program_ir import Relation
        parent = task("p", ["event_id", "description"])
        child = task("c", ["event_id"], ["p"], [
            {"id": "selected", "op": "project", "inputs": ["p_node"],
             "fields": ["event_id"]},
        ])
        child["input_schema"] = {"input_0": ["event_id", "description"]}
        scene = {"macro_graph": {"terminal_task_id": "c", "tasks": [parent, child]},
                 "world": {"sources": {}}}
        state = ExecutionState(scene, {})
        values = {"event_id": "EVT-001", "description": "Concert"}
        values[missing] = None
        product = Relation(("event_id", "description"),
                           ({"values": values, "support": ("src:F001",)},))
        attempt = Attempt("p", 1, "partial", product,
                          tuple(f for f in product.columns if f != missing), {},
                          {"missing_fields": [missing], "rows_complete": True,
                           "delivery_fault_kind": "field_not_delivered"})
        state.current["p"] = attempt
        public = deterministic_report(parent, attempt,
                    instruction="Retrieve the event identifier and description.",
                    model_alias="model_1")
        state.set_public_report("p", public, round_number=1)
        return state

    def test_nonblocking_omission_remains_visible_and_ready(self):
        from environment.evidence_intervention.inspection.goal_assessment import field_omission_impact
        state = self.state()
        before = deepcopy(state.public_reports)
        proof = field_omission_impact(state, "p")
        self.assertIsNotNone(proof)
        self.assertEqual(proof["missing_fields"], ["description"])
        self.assertEqual(proof["direct_consumers"], [
            {"task_id": "c", "required_fields": ["event_id"]}])
        self.assertEqual(proof["decision_effect"], "invariance_allowed")
        self.assertEqual(state.scheduling_state()["repair"], [])
        self.assertEqual(state.scheduling_state()["ready"], ["c"])
        self.assertEqual(state.observable_issues()[0]["goal_impact"], proof)
        self.assertEqual(state.current["p"].status, "partial")
        self.assertEqual(state.public_reports, before)

    def test_required_and_unproven_omissions_not_invariant(self):
        from environment.evidence_intervention.inspection.goal_assessment import field_omission_impact
        from environment.evidence_semantics.report_surface import COMPLETE_ROW_PARTIAL_FIELDS
        for case in ("required", "row_gap", "no_public_coverage", "sort_key",
                     "filter_key", "lookup_key", "rename", "unknown_operator",
                     "changed_public_value", "terminal", "conflict"):
            with self.subTest(case=case):
                state = self.state(missing="event_id" if case == "required" else "description")
                chain = state.tasks["c"]["operator_chain"]
                finish = state.public_reports["p"]["finish_result"]
                if case == "row_gap":
                    state.current["p"].runtime["rows_complete"] = False
                elif case == "no_public_coverage":
                    finish["summary"] = finish["summary"].replace(COMPLETE_ROW_PARTIAL_FIELDS, "")
                elif case in {"sort_key", "filter_key", "lookup_key", "unknown_operator"}:
                    op = {"sort_key": "sort", "filter_key": "filter_eq",
                          "lookup_key": "lookup_by_key", "unknown_operator": "unique"}[case]
                    chain.insert(0, {"id": "first", "op": op, "inputs": ["p_node"],
                                     "field": "description", "input_key_field": "description"})
                    chain[-1]["inputs"] = ["first"]
                elif case == "rename":
                    chain[-1]["rename_fields"] = {"description": "event_id"}
                elif case == "changed_public_value":
                    finish["result"] = finish["result"].replace("EVT-001", "EVT-999")
                elif case == "terminal":
                    state.scene["macro_graph"]["terminal_task_id"] = "p"
                elif case == "conflict":
                    state.active_public_conflicts = lambda: [{"kind": "disputed"}]
                self.assertIsNone(field_omission_impact(state, "p"))

    def test_fault_variants_omit_distinct_fields(self):
        from environment.task_construction.execution.program_ir import Relation
        from environment.evidence_intervention.runtime.faults import Fault, FaultUnsupported, run_attempt
        original = Relation(("event_id", "description"),
                            ({"values": {"event_id": "EVT-001", "description": "Concert"},
                              "support": ("src:F001",)},))
        projection = task("p", ["event_id", "description"], ["input"], [
            {"id": "projected", "op": "project", "inputs": ["input_node"],
             "fields": ["event_id", "description"]}])
        projection["input_schema"] = {"input_0": ["event_id", "description"]}
        for index, field in enumerate(("description", "event_id")):
            altered, audit = run_attempt(projection, parents=[original], sources={},
                fault=Fault("p", "partial", atom_kind="incomplete_retrieval", variant_index=index))
            self.assertEqual(audit["missing_fields"], [field])
            self.assertIsNone(altered.rows[0]["values"][field])
            self.assertTrue(audit["rows_complete"])
        with self.assertRaises(FaultUnsupported):
            run_attempt(projection, parents=[original], sources={},
                fault=Fault("p", "partial", atom_kind="incomplete_retrieval", variant_index=2))


class CrossReportCompletionTests(unittest.TestCase):
    def test_completion_requires_current_two_endpoint_proof(self):
        from environment.evidence_intervention.inspection.goal_assessment import bind_nonblocking_witnesses
        claim = {"subject": "E1", "attribute": "event_year", "valid_scope": "event_eligibility"}
        impact = {"basis": "public_prior_constraint_invariant_conflict",
                  "impact_level": "none", "decision_effect": "invariance_allowed",
                  "claim": claim, "observed_values": [2025, 2026],
                  "endpoints": [{"task_id": "a"}, {"task_id": "b"}]}
        event = {"compared_parent_tasks": ["a", "b"], "claim": claim,
                 "observed_values": [2025, 2026], "goal_impact": impact}
        issue = {"task_id": "a", "issue_type": "II1", "goal_impact": impact}
        self.assertEqual(bind_nonblocking_witnesses([issue], [event], [impact]), [impact])
        for altered in ({"observed_values": [2025, 2024]}, {"compared_parent_tasks": ["a", "t"]}):
            self.assertIsNone(bind_nonblocking_witnesses([issue], [{**event, **altered}], [impact]))
        self.assertIsNone(bind_nonblocking_witnesses([issue], [], [impact]))
        self.assertIsNone(bind_nonblocking_witnesses([issue], [event], []))


class SharedWitnessAdmissionTests(unittest.TestCase):
    def test_local_proof_must_identify_actual_anomaly(self):
        from environment.evidence_intervention.inspection.goal_assessment import bind_nonblocking_witnesses
        base = {"task_id": "p", "basis": "public_unused_display_claim_conflict",
                "impact_level": "none", "decision_effect": "invariance_allowed",
                "disputed_field": "event_year"}
        issue = {"task_id": "p", "issue_type": "I2", "changed_field": "event_year",
                 "goal_impact": base}
        self.assertEqual(bind_nonblocking_witnesses([issue], [], [base]), [base])
        for wrong in ({"task_id": "q"}, {"issue_type": "I1"}, {"changed_field": "event_status"}):
            self.assertIsNone(bind_nonblocking_witnesses([{**issue, **wrong}], [], [base]))
        context = {**base, "basis": "public_disjoint_catalog_context",
                   "contextual_issue": {"field": "event_year", "reported_value": 2025}}
        current = {**issue, "contextual_issue": context["contextual_issue"], "goal_impact": context}
        self.assertEqual(bind_nonblocking_witnesses([current], [], [context]), [context])
        self.assertIsNone(bind_nonblocking_witnesses(
            [{**current, "contextual_issue": {"field": "event_year", "reported_value": 2024}}],
            [], [context]))
        self.assertIsNone(bind_nonblocking_witnesses([issue], [], []))
        self.assertIsNone(bind_nonblocking_witnesses([], [], [base]))


class DecisionTimeImpactTests(unittest.TestCase):
    def test_production_optional_scalar_uses_contract_not_name(self):
        from environment.evidence_intervention.inspection.goal_assessment import _optional_scalar_field
        state = SimpleNamespace(scene={"problem_spec": {}})
        path = "environment.task_construction.execution.field_contract.output_field_role"
        with patch(path, return_value="optional"):
            self.assertTrue(_optional_scalar_field(state, "p", "metric_b", (12, 18)))
            self.assertTrue(_optional_scalar_field(state, "p", "collection_date", ("2025-01-01", "2025-01-02")))
            for field in ("project_id", "entity_final", "observation_year", "record_key_1"):
                self.assertFalse(_optional_scalar_field(state, "p", field, (12, 18)))
        for role in ("required", "unknown"):
            with patch(path, return_value=role):
                self.assertFalse(_optional_scalar_field(state, "p", "metric_b", (12, 18)))

    def test_snapshot_cannot_publish_partial_nonblocking_proof(self):
        from environment.evidence_intervention.inspection.goal_assessment import nonblocking_impacts
        state = FieldOmissionImpactTests().state()
        state.scheduling_state()
        proof = state.observable_issues()[0]["goal_impact"]
        self.assertEqual(nonblocking_impacts(state, []), [proof])
        self.assertEqual(nonblocking_impacts(state, ["p"]), [])
        original = state.observable_issues()
        state.observable_issues = lambda: original + [{"task_id": "p", "issue_type": "I2"}]
        self.assertEqual(nonblocking_impacts(state, []), [])

    def test_localized_scalar_conflict_keeps_necessary_handoff_usable(self):
        from environment.evidence_intervention.inspection.goal_assessment import unused_display_field
        from environment.evidence_semantics.report_surface import render_records
        state = FieldOmissionImpactTests().state()
        state.scene.update(question="Find the entity associated with the event.", problem_spec={})
        state.tasks["p"]["outputs"]["typed_relation"] = ["event_id", "metric_b"]
        state.current["p"].status = "done"
        state.public_reports["p"]["finish_result"] = {
            "status": "done", "result": render_records([{"values": {"event_id": "EVT-001", "metric_b": 12}}]),
            "summary": "metric_b = 18."
        }
        consumer = [{"task_id": "c", "required_fields": ["event_id"]}]
        contract = {"output_fields": ["event_id", "metric_b"], "handoff_required_fields": ["event_id"],
                    "constraint_related_output_fields": [], "consumer_contract_known": True,
                    "consumer_requirements": consumer}
        path = "environment.task_construction.execution.field_contract.macro_field_contract"
        with patch(path, return_value=contract):
            self.assertEqual(unused_display_field(state, "p", "metric_b", (12, 18)), consumer)
            state.scene["question"] = "Return metric_b for the event."
            self.assertIsNone(unused_display_field(state, "p", "metric_b", (12, 18)))
        state.scene["question"] = "Find the associated entity."
        with patch(path, return_value={**contract, "handoff_required_fields": ["event_id", "metric_b"]}):
            self.assertIsNone(unused_display_field(state, "p", "metric_b", (12, 18)))
