"""Execute both authorized archive endpoints and test post-failure switching."""
from copy import deepcopy
import unittest

from environment.generate_question.planning.task_plan import make_spec
from environment.generate_question.authoring.question import reference_question
from environment.generate_question.auditing.quality import compile_and_validate, validate_replay
from environment.generate_question.execution.alternative_access import (
    PRIMARY, MIRROR, SOURCE, descriptor, eligible, frozen_alternative,
    route_options, choose_route, audit_alternative_access,
)
from environment.tests.question.test_question_generation import fixture
from environment.trusted.main.prompt_renderer import source_catalog, o1_initial_instruction
from environment.trusted.main.action_assignment import proposed_template_action
from environment.untrusted.state_machine import ExecutionState, deterministic_report
from environment.untrusted.runtime.faults import Fault, relation_rows
from environment.untrusted.runtime.evidence_planning import plan_evidence_batch
from environment.untrusted.rewards.decision_reward_state import capture_decision_state
from environment.untrusted.orchestration.action_binding import bind_tasks
from environment.untrusted.recovery_continuation import execute_received_batch


class AlternativeAcquisitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for ordinal in range(80):
            if frozen_alternative(17, ordinal) is None:
                continue
            try:
                spec = make_spec(fixture(), seed=17, ordinal=ordinal)
                cls.scene = compile_and_validate(spec, reference_question(spec))
            except ValueError:
                continue
            break
        else:
            raise AssertionError("no_valid_mirrored_archive_fixture")
        cls.task = next(t for t in cls.scene["macro_graph"]["tasks"] if eligible(cls.scene, t))
        cls.tid = cls.task["task_id"]
        cls.catalog = source_catalog(cls.scene)

    def prefix(self):
        state = ExecutionState(self.scene, {})
        for rnd, wave in enumerate(self.scene["macro_graph"]["reference_waves"], 1):
            if self.tid in wave:
                return state, rnd
            for tid in wave:
                attempt = state.register(tid)
                report = deterministic_report(state.tasks[tid], attempt,
                    instruction="Return the requested evidence.", model_alias="model_1")
                state.set_public_report(tid, report, round_number=rnd)
        self.fail("missing_archive_wave")

    def test_frozen_equivalence_and_public_route(self):
        url = descriptor(self.scene["problem_spec"])["mirror_url"]
        self.assertIn(url, o1_initial_instruction(self.scene))
        self.assertEqual(validate_replay(self.scene)["status"], "valid")
        self.assertEqual(audit_alternative_access(self.scene), [])
        state, rnd = self.prefix()
        a, b = deepcopy(state), deepcopy(state)
        primary = a.register(self.tid)
        alternate = b.register(self.tid, acquisition_route=MIRROR)
        self.assertEqual(relation_rows(primary.product), relation_rows(alternate.product))
        self.assertEqual(alternate.runtime["acquisition_endpoint"], url)
        self.assertEqual(a.total_cost, b.total_cost)
        self.assertEqual(self.scene["world"]["sources"][SOURCE]["observations"],
            self.scene["world"]["acquisition_mirrors"][SOURCE]["observations"])
        corrupted = deepcopy(self.scene)
        corrupted["world"]["acquisition_mirrors"][SOURCE]["observations"][0]["values"]["project_id"] = "forged"
        self.assertIn("alternative_archive_not_equivalent", audit_alternative_access(corrupted))
        other = next(t for t in self.scene["macro_graph"]["tasks"] if not eligible(self.scene,t))
        from environment.generate_question.execution.alternative_access import task_for_route
        with self.assertRaisesRegex(ValueError, "unauthorized_alternative"):
            task_for_route(self.scene, other, MIRROR)

    def test_both_routes_bind_one_clean_goal(self):
        state, rnd = self.prefix()
        schedule = state.scheduling_state()
        snapshot = capture_decision_state(state, round_number=rnd,
            repairs=[], ready=schedule["ready"], blocked=schedule["blocked"],
            max_parallel_tasks=12, catalog=self.catalog, model_alias="model_1",
            event_pending=False, can_complete=False)
        _, assignments = plan_evidence_batch(state,[self.tid],round_number=rnd,
            repairs=[],catalog=self.catalog,model_alias="model_1")
        action = proposed_template_action(assignments)
        primary = action["params"]["tasks"][0]
        bound = bind_tasks([primary], snapshot)
        self.assertTrue(bound["valid"], bound)
        self.assertEqual(bound["selected"][0]["selected_acquisition_route"], PRIMARY)
        options = route_options(self.scene, self.task, self.catalog)
        alternate = deepcopy(primary)
        alternate["task_instruction"] += " Use the equivalent archive at " + options[1]["endpoint"] + "."
        alternate["tools"] = options[1]["tools"]
        # Replace the primary known endpoint when both are direct extract.
        if options[0]["endpoint"]:
            alternate["task_instruction"] = alternate["task_instruction"].replace(options[0]["endpoint"], SOURCE)
        bound = bind_tasks([alternate], snapshot)
        self.assertTrue(bound["valid"], bound)
        self.assertEqual(bound["selected"][0]["selected_acquisition_route"], MIRROR)
        self.assertFalse(bind_tasks([primary, alternate], snapshot)["valid"])
        self.assertIsNone(choose_route(options, "https://evidence-fake.example.invalid/entity_index/record", alternate["tools"]))

    def test_missing_primary_switches_and_recovers_without_new_macro(self):
        state, rnd = self.prefix()
        _, assignments = plan_evidence_batch(state,[self.tid],round_number=rnd,
            repairs=[],catalog=self.catalog,model_alias="model_1")
        first = proposed_template_action(assignments)["params"]["tasks"][0]
        failed = state.register(self.tid, fault=Fault(self.tid, "missing"))
        report = deterministic_report(self.task, failed, instruction=first["task_instruction"],
                                      model_alias="model_1")
        state.set_public_report(self.tid, report, round_number=rnd)
        schedule = state.scheduling_state()
        self.assertIn(self.tid, schedule["repair"])
        snapshot = capture_decision_state(state, round_number=rnd+1,
            repairs=schedule["repair"], ready=schedule["ready"], blocked=schedule["blocked"],
            max_parallel_tasks=12, catalog=self.catalog, model_alias="model_1",
            event_pending=False, can_complete=False)
        requests, assignments = plan_evidence_batch(state,[self.tid],round_number=rnd+1,
            repairs=[self.tid],catalog=self.catalog,model_alias="model_1")
        self.assertTrue(all(r["acquisition_route"] == MIRROR for r in requests))
        action = proposed_template_action(assignments)
        bound = bind_tasks(action["params"]["tasks"], snapshot)
        self.assertTrue(bound["valid"], bound)
        self.assertEqual(bound["selected"][0]["selected_acquisition_route"], MIRROR)
        recovered, audit = execute_received_batch(state,[self.tid],action["params"]["tasks"],
            rnd=rnd+1,settings={"max_parallel_tasks":12,"max_retries":1,"model_alias":"model_1"},
            max_cost=1000)
        self.assertEqual(audit["status"], "executed")
        self.assertEqual(recovered.current[self.tid].runtime["acquisition_route"], MIRROR)
        self.assertEqual(recovered.current[self.tid].status, "done")
        self.assertEqual(state.current[self.tid].status, "missing")
        self.assertNotIn(self.tid, audit["next"]["remaining_repairs"])
        self.assertEqual(set(recovered.tasks), set(state.tasks))
