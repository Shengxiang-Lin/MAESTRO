"""Execute both authorized archive endpoints and test post-failure switching."""
from copy import deepcopy
import unittest

from environment.task_construction.planning.task_plan import make_spec
from environment.task_construction.authoring.question import reference_question
from environment.task_construction.auditing.quality import compile_and_validate, validate_replay
from environment.task_construction.execution.alternative_access import (
    PRIMARY, MIRROR, SOURCE, descriptor, eligible, frozen_alternative,
    route_options, choose_route, audit_alternative_access,
)
from environment.tests.task_construction.test_question_generation import fixture
from environment.trajectory_synthesis.main.prompt_renderer import source_catalog, o1_initial_instruction
from environment.trajectory_synthesis.main.action_assignment import proposed_template_action
from environment.evidence_intervention.state_machine import ExecutionState, deterministic_report
from environment.evidence_intervention.runtime.faults import Fault, relation_rows
from environment.evidence_intervention.runtime.evidence_planning import plan_evidence_batch
from environment.evidence_intervention.rewards.decision_reward_state import capture_decision_state
from environment.evidence_intervention.orchestration.action_binding import bind_tasks
from environment.evidence_intervention.recovery_continuation import execute_received_batch


class AlternativeAcquisitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for ordinal in range(80):
            if frozen_alternative(17, ordinal) is None:
                continue
            try:
                spec = make_spec(fixture(), seed=17, ordinal=ordinal)
                if (descriptor(spec) or {}).get("policy") != "mirrored_archive_access":
                    continue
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
        from environment.task_construction.execution.alternative_access import task_for_route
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


    def test_trusted_reference_and_untrusted_fork_replay(self):
        import json
        from environment.trajectory_synthesis.subagent.realize import realize_scene
        from environment.trajectory_synthesis.main.trajectory_builder import build_episode
        from environment.data_export.canonical_reward_replay import replay_canonical_decisions
        from environment.evidence_intervention.trajectory_builder import build_faulted_decision
        from environment.evidence_intervention.decision_reward_replay import replay_reward_states
        from environment.evidence_intervention.recovery_continuation import simulate_recovery_continuation

        reports = [{**deepcopy(row),
            "finish_result": {"status": "done",
                              "result": "Observed: " + json.dumps(row["answer"]),
                              "summary": "Grounded observations " + json.dumps(row["answer"])},
            "report_authoring": {"status": "accepted"}}
            for row in realize_scene(self.scene)["macro_tasks"]]
        episode, turns, _, status = build_episode(self.scene, reports)
        self.assertEqual(status["status"], "accepted", status)
        clean_states, _ = replay_canonical_decisions(
            self.scene, episode, turns, reports, model_alias="model_1")
        round_number = next(i for i, wave in enumerate(
            self.scene["macro_graph"]["reference_waves"], 1) if self.tid in wave)
        clean_snapshot = clean_states[("clean:" + self.scene["task_id"], round_number)]
        clean_goal = next(o for o in clean_snapshot["actionable"] if o["task_id"] == self.tid)
        self.assertEqual([r["route"] for r in clean_goal["acquisition_routes"]], [PRIMARY, MIRROR])
        fork, _, private = build_faulted_decision(
            self.scene, reports, episode, branch_round=round_number + 1,
            faults=[Fault(self.tid, "missing")], max_parallel_tasks=12, max_cost=1000)
        settings = private["decision_reward_settings"]
        snapshot = replay_reward_states(self.scene, fork, private, **settings)[0]
        action = fork["trajectory"][-1]
        bound = bind_tasks(action["params"]["tasks"], snapshot)
        self.assertTrue(bound["valid"], bound)
        choice = next(o for o in bound["selected"] if o["task_id"] == self.tid)
        self.assertEqual(choice["selected_acquisition_route"], MIRROR)
        recovery = simulate_recovery_continuation(
            self.scene, fork, private, max_cost=1000)
        self.assertEqual(recovery["branches"]["reference"]["status"], "executed")
        slot = recovery["branches"]["reference"]["task_ids"].index(self.tid)
        self.assertEqual(recovery["branches"]["reference"]["returned"][slot]["finish_result"]["status"], "done")

class IndependentSubjectAcquisitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from environment.task_construction.execution.alternative_access import INDEPENDENT_POLICY
        for ordinal in range(100):
            try:
                spec = make_spec(fixture(), seed=17, ordinal=ordinal)
                if (descriptor(spec) or {}).get("policy") != INDEPENDENT_POLICY:
                    continue
                cls.scene = compile_and_validate(spec, reference_question(spec))
            except ValueError:
                continue
            break
        else:
            raise AssertionError("no_independent_subject_fixture")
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
                state.set_public_report(tid, deterministic_report(
                    state.tasks[tid], attempt, instruction="Return requested evidence.",
                    model_alias="model_1"), round_number=rnd)
        self.fail("missing_subject_wave")

    def test_independent_producer_is_not_mirror_or_corroboration(self):
        from environment.task_construction.execution.alternative_access import INDEPENDENT, REGISTRY
        from environment.task_construction.planning.evidence_plan import equivalent_subject_producers
        self.assertIn("independent_subject_registry", equivalent_subject_producers("project_reference"))
        self.assertEqual(equivalent_subject_producers("qualified_event_reference"), [])
        self.assertEqual(equivalent_subject_producers("corroborated_reference"), [])
        self.assertEqual(audit_alternative_access(self.scene), [])
        self.assertEqual(validate_replay(self.scene)["status"], "valid")
        self.assertIn(REGISTRY, o1_initial_instruction(self.scene))
        state, _ = self.prefix()
        a, b = deepcopy(state), deepcopy(state)
        x = a.register(self.tid)
        y = b.register(self.tid, acquisition_route=INDEPENDENT)
        self.assertEqual([row["values"] for row in x.product.rows],
                         [row["values"] for row in y.product.rows])
        self.assertNotEqual(relation_rows(x.product), relation_rows(y.product))
        refs = {ref for row in y.product.rows for ref in row["support"]}
        self.assertTrue(any(ref.startswith(REGISTRY + ":") for ref in refs))
        self.assertFalse(any(ref.startswith("project_ref:") for ref in refs))
        self.assertTrue(refs <= set(b.fact_index))
        self.assertEqual(y.runtime["acquisition_route"], INDEPENDENT)
        broken = deepcopy(self.scene)
        broken["world"]["acquisition_alternatives"][REGISTRY]["observations"][0]["values"]["entity_0"] = "forged"
        self.assertTrue(audit_alternative_access(broken))

    def test_received_handoff_binds_actual_independent_producer(self):
        from environment.task_construction.execution.alternative_access import INDEPENDENT, REGISTRY
        from environment.evidence_intervention.inspection.goal_support import received_handoff
        state, rnd = self.prefix()
        # An authorized alternative in the source catalog is not acquired.
        self.assertIsNone(received_handoff(state, self.tid))
        attempt = state.register(self.tid, acquisition_route=INDEPENDENT)
        self.assertIsNone(received_handoff(state, self.tid))
        report = deterministic_report(self.task, attempt,
                                      instruction="Retrieve from subject registry.",
                                      model_alias="model_1")
        state.set_public_report(self.tid, report, round_number=rnd)
        witness = received_handoff(state, self.tid)
        self.assertIsNotNone(witness)
        self.assertEqual(witness["task"]["source_ids"], [REGISTRY])
        self.assertTrue(witness["direct_fact_refs"])
        self.assertTrue(all(ref.startswith(REGISTRY + ":") for ref in witness["direct_fact_refs"]))
        # The separate source is valid evidence, but not the same frozen
        # provenance. Do not use it as an unchanged-handoff proof.
        self.assertIsNone(received_handoff(state, self.tid, require_unchanged=True))
        altered = deepcopy(report)
        altered["finish_result"]["result"] = "Uncited replacement result."
        state.set_public_report(self.tid, altered, round_number=rnd)
        self.assertIsNone(received_handoff(state, self.tid))

    def test_missing_delivery_switches_to_independent_acquisition(self):
        from environment.task_construction.execution.alternative_access import INDEPENDENT, REGISTRY
        state, rnd = self.prefix()
        attempt = state.register(self.tid, fault=Fault(self.tid, "missing"))
        state.set_public_report(self.tid, deterministic_report(
            self.task, attempt, instruction="Read project_ref.",
            model_alias="model_1"), round_number=rnd)
        scheduling = state.scheduling_state()
        snapshot = capture_decision_state(state, round_number=rnd+1,
            repairs=scheduling["repair"], ready=scheduling["ready"],
            blocked=scheduling["blocked"], max_parallel_tasks=12,
            catalog=self.catalog, model_alias="model_1", event_pending=False, can_complete=False)
        requests, assignments = plan_evidence_batch(state, [self.tid], round_number=rnd+1,
            repairs=[self.tid], catalog=self.catalog, model_alias="model_1")
        self.assertEqual(requests[0]["acquisition_route"], INDEPENDENT)
        action = proposed_template_action(assignments)
        self.assertIn(REGISTRY, action["params"]["tasks"][0]["task_instruction"])
        bound = bind_tasks(action["params"]["tasks"], snapshot)
        self.assertTrue(bound["valid"], bound)
        self.assertEqual(bound["selected"][0]["selected_acquisition_route"], INDEPENDENT)
        recovered, audit = execute_received_batch(state, [self.tid], action["params"]["tasks"],
            rnd=rnd+1, settings={"max_parallel_tasks":12,"max_retries":1,"model_alias":"model_1"}, max_cost=1000)
        self.assertEqual(audit["status"], "executed")
        self.assertEqual(recovered.current[self.tid].status, "done")
        self.assertEqual(recovered.current[self.tid].runtime["acquisition_route"], INDEPENDENT)
        self.assertNotIn(self.tid, audit["next"]["remaining_repairs"])

    def test_independent_route_survives_canonical_and_intervention_replay(self):
        import json
        import tempfile
        from pathlib import Path
        from environment.task_construction.execution.alternative_access import INDEPENDENT
        from environment.trajectory_synthesis.subagent.realize import realize_scene
        from environment.trajectory_synthesis.main.trajectory_builder import build_episode
        from environment.data_export.canonical_reward_replay import replay_canonical_decisions
        from environment.evidence_intervention.trajectory_builder import build_faulted_decision
        from environment.evidence_intervention.decision_reward_replay import replay_reward_states
        from environment.evidence_intervention.recovery_continuation import simulate_recovery_continuation
        from environment.maintenance.audit_evidence_opportunities import audit_opportunities

        reports = [{**deepcopy(row),
            "finish_result": {"status": "done",
                              "result": "Observed: " + json.dumps(row["answer"]),
                              "summary": "Grounded observations " + json.dumps(row["answer"])},
            "report_authoring": {"status": "accepted"}}
            for row in realize_scene(self.scene)["macro_tasks"]]
        episode, turns, _, status = build_episode(self.scene, reports)
        self.assertEqual(status["status"], "accepted", status)
        clean_states, _ = replay_canonical_decisions(
            self.scene, episode, turns, reports, model_alias="model_1")
        rnd = next(i for i, wave in enumerate(
            self.scene["macro_graph"]["reference_waves"], 1) if self.tid in wave)
        clean_snapshot = clean_states[("clean:" + self.scene["task_id"], rnd)]
        clean_goal = next(o for o in clean_snapshot["actionable"] if o["task_id"] == self.tid)
        self.assertEqual([r["route"] for r in clean_goal["acquisition_routes"]], [PRIMARY, INDEPENDENT])
        fork, _, private = build_faulted_decision(
            self.scene, reports, episode, branch_round=rnd + 1,
            faults=[Fault(self.tid, "missing")], max_parallel_tasks=12, max_cost=1000)
        snapshot = replay_reward_states(self.scene, fork, private, **private["decision_reward_settings"])[0]
        bound = bind_tasks(fork["trajectory"][-1]["params"]["tasks"], snapshot)
        self.assertTrue(bound["valid"], bound)
        choice = next(o for o in bound["selected"] if o["task_id"] == self.tid)
        self.assertEqual(choice["selected_acquisition_route"], INDEPENDENT)
        recovery = simulate_recovery_continuation(self.scene, fork, private, max_cost=1000)
        self.assertEqual(recovery["branches"]["reference"]["status"], "executed")
        slot = recovery["branches"]["reference"]["task_ids"].index(self.tid)
        self.assertEqual(recovery["branches"]["reference"]["returned"][slot]["finish_result"]["status"], "done")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scenes.jsonl"
            path.write_text(json.dumps(self.scene) + "\n", encoding="utf-8")
            audit = audit_opportunities(path)["alternative_acquisition"]
        self.assertEqual(audit["independent_scenes"], 1)
        self.assertEqual(audit["independent_full_goal_replay_passed"], 1)
        self.assertGreater(audit["independent_available_records"], 0)
        self.assertEqual(audit["canonical_reference_uses_independent_source"], 0)
