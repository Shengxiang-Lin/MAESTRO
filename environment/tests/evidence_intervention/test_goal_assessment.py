"""Goal completion must follow public operands, not a successful guess."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from environment.tests.evidence_intervention.test_joint_evidence import report, task
from environment.tests.evidence_intervention.test_intervention_decisions import journal, trial
from environment.evidence_intervention.inspection.goal_assessment import completion_template
from environment.evidence_intervention.inspection.historical_completion import (
    terminal_derivation, terminal_nonblocking_completion,
)
from environment.evidence_intervention.inspection.joint_evidence import joint_witness
from environment.evidence_intervention.scenario.single_turn_selection import select_single_turn_candidates
from environment.evidence_intervention.rewards.decision_reward_state import capture_decision_state
from environment.evidence_intervention.decision_reward_replay import replay_reward_states


def fixture():
    p = task("p", ["case_id", "metric_a"])
    q = task("q", ["case_id", "metric_b"])
    join = {"id": "joined", "op": "join", "inputs": ["p_node", "q_node"],
            "left_on": "case_id", "right_on": "case_id"}
    derive = {"id": "calc", "op": "derive_arithmetic", "inputs": ["joined"],
              "left_field": "metric_a", "right_field": "metric_b",
              "operation": "ratio", "round_digits": 2, "output_field": "answer"}
    terminal = task("t", ["answer"], ["p", "q"], [join, derive])
    terminal["input_schema"] = {"input_0": ["case_id", "metric_a"],
                                "input_1": ["case_id", "metric_b"]}
    tasks = {x["task_id"]: x for x in (p, q, terminal)}
    reports = {
        "p": report("Dossier-a (209)"),
        "q": report("Dossier-a (76)"),
        "t": report("275.0", "Match using case id = case id. Calculate ratio "
                    "of metric a, metric b. Round to 2 decimal places."),
    }
    scene = {"task_id": "Q", "macro_graph": {"terminal_task_id": "t",
             "reference_waves": [["p", "q"], ["t"]], "tasks": list(tasks.values())},
             "gold_answer": [{"answer": 2.75}]}
    scheduling = {"repair": ["t"], "ready": [], "blocked": []}
    state = SimpleNamespace(scene=scene, tasks=tasks, public_reports=reports,
                            current={"p": object(), "q": object(), "t": object()},
                            cross_source_checks_enabled=True)
    state.public_status = lambda tid: (reports.get(tid, {}).get("finish_result", {})
                                       .get("status", "not_returned"))
    state.usable = lambda tid, required=None: tid != "t" and state.public_status(tid) == "done"
    state.visible_discrepancy = lambda tid: (
        (joint_witness(terminal, tasks, reports) or {}).get("evidence") if tid == "t" else None)
    state.active_public_conflicts = lambda: []
    state.scheduling_state = lambda: scheduling
    state.observable_issues = lambda: [{"task_id": "t", "kind": "arithmetic_inconsistency",
                                       "reported_round": 2, "evidence": "Returned ratio disagrees."}]
    state._dependents = lambda tid: {"t"} if tid in ("p", "q") else set()
    state.ready = lambda tid: False
    return state, scheduling


class GoalAssessmentTests(unittest.TestCase):
    def test_historical_adapter_cannot_resolve_typed_contracts(self):
        from environment.evidence_intervention.inspection.historical_completion import assess_historical_completion
        state, scheduling = fixture()
        state.scene["problem_spec"] = {"macro_plan": {"goal_spec": {"operations": []}}}
        self.assertIsNone(terminal_derivation(state, scheduling))
        self.assertIsNone(terminal_nonblocking_completion(state, scheduling))
        self.assertIsNone(assess_historical_completion(state, scheduling))

    def test_public_operands_support_completion_without_repairing_product(self):
        state, scheduling = fixture()
        before = deepcopy(state.public_reports)
        proof = terminal_derivation(state, scheduling)
        self.assertIsNotNone(proof)
        self.assertEqual(proof["derived_answer"], "2.75")
        self.assertEqual(proof["bypassed_repairs"], ["t"])
        action = completion_template(proof, state.public_reports)
        self.assertEqual(action["params"], {"answer": "2.75"})
        self.assertNotIn("275.0", action["reasoning"])
        self.assertIn("Dossier-a (76)", action["reasoning"])
        snapshot = capture_decision_state(
            state, round_number=3, repairs=[], ready=[], blocked=[],
            max_parallel_tasks=4, catalog={}, model_alias="model_1",
            event_pending=False, can_complete=True, goal_assessment=proof)
        self.assertTrue(snapshot["scorable"])
        self.assertEqual(snapshot["actionable"], [])
        self.assertEqual(snapshot["completed_task_ids"], ["p", "q"])
        self.assertEqual(snapshot["expected_completion_answer"], "2.75")
        self.assertEqual(state.public_reports, before)
        self.assertEqual(scheduling["repair"], ["t"])

    def test_nonblocking_terminal_requires_public_answer_and_no_pending_work(self):
        state, _ = fixture()
        state.public_reports["t"]["finish_result"]["result"] = "2.75"
        state.usable = lambda tid, required=None: True
        state.effective_answer = lambda: [{"answer": 2.75}]
        issue = {"task_id": "t", "goal_impact": {"task_id": "t",
                  "basis": "public_disjoint_catalog_context", "decision_effect": "invariance_allowed",
                  "impact_level": "none", "contextual_issue": {"field": "registration_date"}}}
        issue["contextual_issue"] = deepcopy(issue["goal_impact"]["contextual_issue"])
        state.observable_issues = lambda: [issue]
        scheduling = {"repair": [], "ready": [], "blocked": []}
        proof = terminal_nonblocking_completion(state, scheduling)
        self.assertIsNotNone(proof)
        self.assertEqual(proof["derived_answer"], "2.75")
        self.assertEqual(proof["bypassed_repairs"], [])
        self.assertIn("does not prevent completion", completion_template(proof, state.public_reports)["reasoning"])
        self.assertIsNone(terminal_nonblocking_completion(state, {**scheduling, "repair": ["t"]}))
        state.public_reports["t"]["finish_result"]["result"] = "275.0"
        self.assertIsNone(terminal_nonblocking_completion(state, scheduling))
        state.public_reports["t"]["finish_result"]["result"] = "2.75"
        issue["goal_impact"]["impact_level"] = "required"
        self.assertIsNone(terminal_nonblocking_completion(state, scheduling))

    def test_final_feedback_nonblocking_local_comparison(self):
        state, _ = fixture()
        terminal = state.tasks["t"]
        terminal["outputs"]["typed_relation"] = ["higher_count_source"]
        terminal["operator_chain"][-1].update(op="derive_comparison", output_field="higher_count_source")
        state.scene.update(question="Which count is higher, the first or second source?",
                           gold_answer=[{"higher_count_source": "first"}],
                           problem_spec={"macro_plan": {"goal_resolution": {"kind": "comparison"},
                                         "goal": {"answer_field": "higher_count_source"}}})
        state.public_reports.pop("t")
        state.current.pop("t")
        state.usable = lambda tid, required=None: tid in state.public_reports
        state.ready = lambda tid: tid == "t"
        state.visible_discrepancy = lambda tid: "Optional contextual discrepancy" if tid == "q" else None
        impact = {"task_id": "q", "basis": "public_disjoint_catalog_context",
                  "decision_effect": "invariance_allowed", "impact_level": "none",
                  "contextual_issue": {"field": "review_status"},
                  "direct_consumers": [{"task_id": "t", "required_fields": ["case_id", "metric_b"]}]}
        state.observable_issues = lambda: [{"task_id": "q", "goal_impact": impact,
                                            "contextual_issue": deepcopy(impact["contextual_issue"])}]
        scheduling = {"repair": [], "ready": ["t"], "blocked": []}
        diagnostics = {}
        before = deepcopy(state.public_reports)
        proof = terminal_nonblocking_completion(state, scheduling, diagnostics=diagnostics)
        self.assertIsNotNone(proof)
        self.assertEqual(diagnostics["nonblocking_completion"], "supported")
        self.assertEqual(proof["completion_route"], "main_local")
        self.assertEqual(proof["derived_answer"], "first")
        self.assertEqual(set(proof["public_operands"]), {"p", "q"})
        self.assertEqual(state.public_reports, before)
        self.assertNotIn("t", state.current)
        self.assertIn("review_status", completion_template(proof, state.public_reports)["reasoning"])
        with patch("environment.evidence_intervention.inspection.goal_assessment.nonblocking_impacts",
                   return_value=[impact]):
            snapshot = capture_decision_state(state, round_number=3, repairs=[], ready=[], blocked=[],
                         max_parallel_tasks=4, catalog={}, model_alias="model_1",
                         event_pending=False, can_complete=True, goal_assessment=proof)
        self.assertTrue(snapshot["scorable"])
        self.assertEqual(snapshot["actionable"], [])
        self.assertEqual(snapshot["unobservable_event_held_ready"], [])
        for change, expected in (("wrong_question", "local_goal_not_publicly_replayable"),
                                 ("missing_operand", "local_goal_not_publicly_replayable"),
                                 ("wrong_join_key", "local_goal_not_publicly_replayable"),
                                 ("wrong_gold", "independent_answer_validation_failed"),
                                 ("required", "missing_nonblocking_proof")):
            with self.subTest(change=change):
                old_question = state.scene["question"]
                old_gold = state.scene["gold_answer"]
                old_result = state.public_reports["q"]["finish_result"]["result"]
                if change == "wrong_question":
                    state.scene["question"] = "Retrieve both counts."
                elif change == "missing_operand":
                    state.public_reports["q"]["finish_result"]["result"] = "Not yet retrieved."
                elif change == "wrong_join_key":
                    state.public_reports["q"]["finish_result"]["result"] = "Dossier-b (76)"
                elif change == "wrong_gold":
                    state.scene["gold_answer"] = [{"higher_count_source": "second"}]
                else:
                    impact["impact_level"] = "required"
                self.assertIsNone(terminal_nonblocking_completion(state, scheduling, diagnostics=diagnostics))
                self.assertEqual(diagnostics["nonblocking_completion"], expected)
                state.scene["question"], state.scene["gold_answer"] = old_question, old_gold
                state.public_reports["q"]["finish_result"]["result"] = old_result
                impact["impact_level"] = "none"

    def test_missing_calculation_can_use_public_operands_in_continuation(self):
        state, scheduling = fixture()
        state.public_reports["t"]["finish_result"] = None
        state.public_status = lambda tid: (
            "missing" if tid == "t" else "done" if tid in state.public_reports else "not_returned")
        before = deepcopy(state.public_reports)
        self.assertIsNone(terminal_derivation(state, scheduling))
        proof = terminal_derivation(state, scheduling, allow_missing=True)
        self.assertIsNotNone(proof)
        self.assertTrue(proof["missing_terminal_delivery"])
        self.assertEqual(proof["derived_answer"], "2.75")
        self.assertIn("did not return a result", completion_template(proof, state.public_reports)["reasoning"])
        self.assertEqual(state.public_reports, before)
        for change in ("unknown_operation", "missing_operand", "wrong_gold", "conflict", "other_gap"):
            state, scheduling = fixture()
            state.public_reports["t"]["finish_result"] = None
            state.public_status = lambda tid: (
                "missing" if tid == "t" else "done" if tid in state.public_reports else "not_returned")
            if change == "unknown_operation":
                state.public_reports["t"]["task_instruction"] = "Return a finding."
            elif change == "missing_operand":
                state.public_reports.pop("p")
            elif change == "wrong_gold":
                state.scene["gold_answer"] = [{"answer": 275.0}]
            elif change == "conflict":
                state.active_public_conflicts = lambda: [{"compared_parent_tasks": ["p", "q"]}]
            else:
                scheduling["repair"].append("p")
            self.assertIsNone(terminal_derivation(state, scheduling, allow_missing=True), change)

    def test_missing_operand_wrong_goal_and_conflicting_source_fail_closed(self):
        for change in ("missing", "ambiguous", "wrong_gold", "conflict",
                       "other_gap", "already_correct", "unbound_operation",
                       "source_access"):
            with self.subTest(change=change):
                state, scheduling = fixture()
                if change == "missing":
                    state.public_reports.pop("p")
                elif change == "ambiguous":
                    state.public_reports["p"]["finish_result"]["result"] = "Possibly 209"
                elif change == "wrong_gold":
                    state.scene["gold_answer"] = [{"answer": 275.0}]
                elif change == "conflict":
                    state.active_public_conflicts = lambda: [{"compared_parent_tasks": ["p", "q"]}]
                elif change == "other_gap":
                    scheduling["repair"].append("p")
                elif change == "already_correct":
                    state.public_reports["t"]["finish_result"]["result"] = "2.75"
                elif change == "unbound_operation":
                    state.public_reports["t"]["task_instruction"] = "Return a finding."
                else:
                    state.tasks["t"]["source_ids"] = ["private_source"]
                self.assertIsNone(terminal_derivation(state, scheduling))

    def test_selector_requires_completion_proof_and_no_future_return(self):
        state, scheduling = fixture()
        proof = terminal_derivation(state, scheduling)
        candidate = journal("Earlier and later values disagree")
        audit = candidate["private_audit"]
        audit["evidence_plan"] = []
        audit["decision_reward_states"] = [{
            "scorable": True, "can_complete": True, "expected_completion_answer": "2.75",
            "actionable": [], "max_parallel_tasks": 4, "goal_assessment": proof,
        }]
        candidate["episode"]["trajectory"][0] = {
            "attempt": 2, "action": "complete", "params": {"answer": "2.75"}, "result": {},
        }
        invalid = deepcopy(candidate)
        invalid["episode"]["trajectory"][0]["params"]["answer"] = "275"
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
        state, scheduling = fixture()
        # The replay loop is exercised with a controlled already-received
        # ledger. Rehydration itself is covered by the existing replay suite.
        episode = {"task_id": "Q", "format": "maestro_untrusted_single_turn.v1",
                   "branch_round": 3, "trajectory": [
                       {"attempt": 1, "action": "delegate_task",
                        "result": {"subtask_results": [state.public_reports["p"],
                                                       state.public_reports["q"]]}},
                       {"attempt": 2, "action": "delegate_task",
                        "result": {"subtask_results": [state.public_reports["t"]]}},
                       {"attempt": 3, "action": "complete",
                        "params": {"answer": "2.75"}, "result": {}},
                   ]}
        audit = {"branch_round": 3, "decision_unit": "single_turn",
                 "decision_audit": [{"round": 3, "decision_kind": "complete", "task_ids": []}]}
        module = "environment.evidence_intervention.decision_reward_replay"
        with patch(module + ".ExecutionState", return_value=state), \
                patch(module + "._rehydrate"), patch(module + ".source_catalog", return_value={}):
            witness = {}
            states = replay_reward_states(state.scene, episode, audit, witness_audit=witness)
            self.assertEqual(states[0]["expected_completion_answer"], "2.75")
            self.assertEqual(witness["replayed_requests"], [])
            bad = deepcopy(episode)
            bad["trajectory"][-1]["params"]["answer"] = "275"
            with self.assertRaisesRegex(ValueError, "completion_not_publicly_supported"):
                replay_reward_states(state.scene, bad, audit)
            state.public_reports["q"]["finish_result"]["result"] = "Possibly 76"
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
        from environment.evidence_intervention.reporting.surface import COMPLETE_ROW_PARTIAL_FIELDS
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
        state, _ = fixture()
        state.public_reports["t"]["finish_result"]["result"] = "2.75"
        state.usable = lambda tid, required=None: True
        state.effective_answer = lambda: [{"answer": 2.75}]
        state.visible_discrepancy = lambda tid: None
        claim = {"subject": "E1", "attribute": "event_year", "valid_scope": "event_eligibility"}
        impact = {"basis": "public_prior_constraint_invariant_conflict",
                  "impact_level": "none", "decision_effect": "invariance_allowed",
                  "claim": claim, "observed_values": [2025, 2026],
                  "endpoints": [{"task_id": "p", "direct_consumers": [
                      {"task_id": "t", "required_fields": ["case_id", "metric_a"]}]},
                      {"task_id": "q", "direct_consumers": [
                      {"task_id": "t", "required_fields": ["case_id", "metric_b"]}]}]}
        event = {"compared_parent_tasks": ["p", "q"], "claim": claim,
                 "observed_values": [2025, 2026], "goal_impact": impact}
        state.nonblocking_public_conflicts = lambda: [event]
        state.observable_issues = lambda: [{"task_id": "p", "issue_type": "II1", "goal_impact": impact}]
        scheduling = {"repair": [], "ready": [], "blocked": []}
        proof = terminal_nonblocking_completion(state, scheduling)
        self.assertIsNotNone(proof)
        self.assertEqual(proof["derived_answer"], "2.75")
        self.assertEqual(proof["nonblocking_proofs"], [impact])
        action = completion_template(proof, state.public_reports)
        self.assertIn("2025 and 2026", action["reasoning"])
        for altered in ({"observed_values": [2025, 2024]}, {"compared_parent_tasks": ["p", "t"]}):
            state.nonblocking_public_conflicts = lambda: [{**event, **altered}]
            self.assertIsNone(terminal_nonblocking_completion(state, scheduling))
        state.nonblocking_public_conflicts = lambda: []
        self.assertIsNone(terminal_nonblocking_completion(state, scheduling))
        state.nonblocking_public_conflicts = lambda: [event]
        self.assertIsNone(terminal_nonblocking_completion(state, {**scheduling, "repair": ["q"]}))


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
        from environment.evidence_intervention.reporting.surface import render_records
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
