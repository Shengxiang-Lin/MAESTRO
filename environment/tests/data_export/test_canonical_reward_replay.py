"""Trusted pre-action replay tests over current Task Plans, no remote LLM."""
from copy import deepcopy
import unittest

from environment.data_export.canonical_reward_replay import replay_canonical_decisions
from environment.tests.task_fixtures import canonical_fixture, canonical_reviewed_rows
from environment.tests.task_construction.test_question_pipeline import accepted_reports
from environment.trajectory_synthesis.main.trajectory_builder import build_canonical_episode
from environment.evidence_intervention.rewards.orchestration_reward import score_decision, _legal_optima


class TrustedRewardReplayTests(unittest.TestCase):
    def test_all_ready_goals_and_completion_are_scored_before_action(self):
        for ordinal in range(4):
            with self.subTest(ordinal=ordinal):
                scene = canonical_fixture(ordinal, "medium" if ordinal % 2 == 0 else "hard")
                reports = canonical_reviewed_rows(scene)
                episode, turns, _, status = build_canonical_episode(
                    scene, reports, max_attempts=16,
                )
                self.assertEqual(status["status"], "accepted")
                states, claims = replay_canonical_decisions(
                    scene, episode, turns, reports, model_alias="model_1",
                )
                case = "canonical:" + scene["task_id"]
                tasks = {t["task_id"]: t for t in scene["macro_graph"]["tasks"]}
                # Current reward readiness is limited to the goal/required-delivery closure.
                from environment.evidence_semantics.support import required_process_tasks
                relevant = {scene["macro_graph"]["terminal_task_id"]} | required_process_tasks(scene)
                pending = list(relevant)
                while pending:
                    for parent in tasks[pending.pop()]["depends_on"]:
                        if parent not in relevant:
                            relevant.add(parent)
                            pending.append(parent)
                done = set()
                for turn in turns:
                    rnd = turn["round"]
                    state = states[(case, rnd)]
                    self.assertTrue(state["scorable"])
                    self.assertTrue(state["private_only"])
                    self.assertEqual(state["decision_round"], rnd)
                    if turn["output"]["action"] == "delegate_task":
                        self.assertFalse(state["can_complete"])
                        self.assertIsNone(state["expected_completion_answer"])
                        expected = {tid for tid, task in tasks.items()
                                    if tid in relevant and tid not in done
                                    and set(task["depends_on"]) <= done}
                        self.assertEqual({a["task_id"] for a in state["actionable"]}, expected)
                        self.assertEqual(state["max_parallel_tasks"], len(expected))
                        self.assertEqual(set(state["completed_task_ids"]), done)
                        self.assertTrue(all(a["kind"] == "new" for a in state["actionable"]))
                        done.update(scene["macro_graph"]["reference_waves"][rnd - 1])
                    else:
                        self.assertTrue(state["can_complete"])
                        self.assertEqual(state["actionable"], [])
                        self.assertEqual(score_decision(turn["output"], state)["reward"], 1.0)
                        wrong = deepcopy(turn["output"])
                        wrong["params"]["answer"] = "WRONG"
                        self.assertEqual(score_decision(wrong, state)["reward"], -1.0)
                self.assertEqual(len(states), len(turns))
                self.assertEqual(len(claims), len(turns) - 1)
                for row in claims:
                    self.assertEqual(row["round_sample_id"], case)
                    self.assertTrue(all(c["observed_in_round"] < row["main_can_act_from_round"]
                                        for c in row["claim_nodes"]))

    def test_public_goal_completion_replays_without_terminal_report(self):
        import json
        from environment.tests.task_construction.test_question_generation import fixture
        from environment.task_construction.planning.task_plan import make_spec
        from environment.task_construction.authoring.question import reference_question
        from environment.task_construction.auditing.quality import compile_and_validate
        from environment.evidence_semantics.support import replay_public_goal

        # A generated current Goal Plan, not a mock of the completion proof.
        for ordinal in range(64):
            try:
                spec = make_spec(fixture(), seed=17, ordinal=ordinal)
                scene = compile_and_validate(spec, reference_question(spec))
            except ValueError:
                continue
            graph = scene["macro_graph"]
            terminal = graph["terminal_task_id"]
            tasks = {t["task_id"]: t for t in graph["tasks"]}
            if graph["reference_waves"][-1] != [terminal]:
                continue
            reports = accepted_reports(scene)
            for row in reports:
                if row["macro_task_id"] in tasks[terminal]["depends_on"]:
                    # Use complete, cited public rows; no private operand is
                    # supplied to replay_public_goal.
                    row["finish_result"]["result"] = json.dumps(
                        row["answer_with_provenance"], ensure_ascii=False,
                    )
            delivered = {r["macro_task_id"]: r for r in reports
                         if r["macro_task_id"] != terminal}
            proof = replay_public_goal(scene, delivered)
            if (not proof.get("completion_supported")
                    or not proof.get("main_local_recommended")):
                continue
            break
        else:
            self.fail("No generated public-only local completion fixture")

        from unittest.mock import patch
        from environment.evidence_semantics.decision import analyze_decision
        observed_prefixes = []
        def observe(state, **kwargs):
            observed_prefixes.append(tuple(state.public_reports))
            return analyze_decision(state, **kwargs)

        with patch("environment.evidence_semantics.decision.analyze_decision",
                   side_effect=observe):
            episode, turns, _, status = build_canonical_episode(scene, reports)
        self.assertEqual(status["status"], "accepted")
        expected_prefixes = [()]
        for wave in graph["reference_waves"][:-1]:
            expected_prefixes.append(expected_prefixes[-1] + tuple(wave))
        self.assertEqual(observed_prefixes, expected_prefixes)

        # A proposed wave must be rejected before authoring, not discovered
        # later by reward replay. No rejected trajectory is published.
        def blocked_frontier(state, **kwargs):
            context = analyze_decision(state, **kwargs)
            context.ready = []
            return context
        with patch("environment.evidence_semantics.decision.analyze_decision",
                   side_effect=blocked_frontier), patch(
                       "environment.trajectory_synthesis.main.trajectory_builder.author_canonical_delegation"
                   ) as author:
            rejected, rejected_turns, rejected_audit, failure = build_canonical_episode(scene, reports)
        author.assert_not_called()
        self.assertIsNone(rejected)
        self.assertEqual((rejected_turns, rejected_audit), ([], []))
        self.assertEqual(failure["cause"], "shared_goal_dispatch_not_supported")
        self.assertEqual(failure["issue"], "reference_wave_not_ready")
        self.assertEqual(failure["round"], 1)
        self.assertTrue(status["main_local_goal_resolution"])
        self.assertEqual(len(turns), len(graph["reference_waves"]))
        before = deepcopy((episode, turns, reports))
        states, claims = replay_canonical_decisions(
            scene, episode, turns, reports, model_alias="model_1",
        )
        case = "canonical:" + scene["task_id"]
        final = states[(case, len(turns))]
        self.assertTrue(final["can_complete"])
        self.assertTrue(final["scorable"])
        self.assertEqual(final["actionable"], [])
        self.assertEqual(final["decision_context"]["schema"], "maestro.evidence_semantics.v2")
        from environment.evidence_intervention.rewards.decision_reward_state import completion_proof_digest
        self.assertNotIn("completion", final["decision_context"])
        self.assertEqual(final["decision_context"]["completion_sha256"], completion_proof_digest(final["goal_assessment"]))
        self.assertNotIn(terminal, final["completed_task_ids"])
        self.assertEqual(score_decision(turns[-1]["output"], final)["reward"], 1.0)
        self.assertEqual(len(claims), len(turns) - 1)
        self.assertEqual((episode, turns, reports), before)
        self.assertTrue(all(not states[(case, i)]["can_complete"]
                            for i in range(1, len(turns))))

        # A changed process contract is a new frozen fixture, not a mutation
        # of an already audited Scene. Prove that tampering is still rejected.
        from environment.schema import digest
        from environment.task_construction.planning.task_plan import SALT, validate_spec
        mandatory_spec = deepcopy(scene["problem_spec"])
        mandatory_spec["macro_plan"]["process_obligations"] = [
            {"kind": "required_delivery", "task_id": terminal}]
        self.assertIn("task_plan_frozen_hash_mismatch", validate_spec(mandatory_spec))
        def freeze(spec):
            spec["knowledge_contract_hash"] = digest(
                spec["macro_plan"], spec["knowledge_witness"],
                spec["seed"], spec["ordinal"], SALT)
        invalid = deepcopy(mandatory_spec)
        invalid["macro_plan"]["process_obligations"][0]["task_id"] = "missing_owner"
        freeze(invalid)
        self.assertIn("task_plan_invalid_process_obligations", validate_spec(invalid))
        freeze(mandatory_spec)
        mandatory = compile_and_validate(mandatory_spec, scene["question"])
        self.assertEqual(mandatory["macro_graph"], graph)
        mandatory_reports = accepted_reports(mandatory)
        for row in mandatory_reports:
            if row["macro_task_id"] in tasks[terminal]["depends_on"]:
                row["finish_result"]["result"] = json.dumps(
                    row["answer_with_provenance"], ensure_ascii=False)
        required_episode, required_turns, _, required_status = build_canonical_episode(
            mandatory, mandatory_reports)
        self.assertEqual(required_status['status'], 'accepted')
        self.assertFalse(required_status['main_local_goal_resolution'])
        self.assertEqual(len(required_turns), len(turns) + 1)
        required_states, _ = replay_canonical_decisions(
            mandatory, required_episode, required_turns, mandatory_reports, model_alias='model_1')
        self.assertFalse(required_states[(case, len(turns))]["can_complete"])
        required_final = required_states[(case, len(required_turns))]
        self.assertTrue(required_final['can_complete'])
        self.assertIn(terminal, required_final['completed_task_ids'])

        for field in ("format", "evidence_semantics_version"):
            legacy = deepcopy(episode)
            legacy.pop(field)
            with self.subTest(missing=field), self.assertRaisesRegex(
                    ValueError, "trusted_reward_current_typed_goal_required"):
                replay_canonical_decisions(scene, legacy, turns, reports, model_alias="model_1")
        for field, value in (
            ("format", "orchestra_o1_main_trajectory.v3"),
            ("evidence_semantics_version", "maestro.evidence_semantics.v1"),
        ):
            legacy = deepcopy(episode)
            legacy[field] = value
            with self.subTest(retired=field), self.assertRaisesRegex(
                    ValueError, "trusted_reward_current_typed_goal_required"):
                replay_canonical_decisions(scene, legacy, turns, reports, model_alias="model_1")

        wrong, wrong_turns = deepcopy((episode, turns))
        wrong["trajectory"][-1]["params"]["answer"] = "WRONG"
        wrong_turns[-1]["output"]["params"]["answer"] = "WRONG"
        with self.assertRaisesRegex(ValueError, "trusted_reward_invalid_completion"):
            replay_canonical_decisions(scene, wrong, wrong_turns, reports, model_alias="model_1")

    def test_shared_canonical_dispatch_guard(self):
        from types import SimpleNamespace
        from environment.evidence_semantics.decision import canonical_dispatch_issue
        context = SimpleNamespace(completion=None, repairs=[], ready=["a", "b"],
                                  scheduling={"repair": []})
        self.assertIsNone(canonical_dispatch_issue(context, ["a"]))
        self.assertIsNone(canonical_dispatch_issue(context, ["a", "b"]))
        self.assertEqual(canonical_dispatch_issue(context, ["a", "a"]),
                         "invalid_reference_wave")
        self.assertEqual(canonical_dispatch_issue(context, []), "invalid_reference_wave")
        self.assertEqual(canonical_dispatch_issue(context, ["c"]), "reference_wave_not_ready")
        context.repairs = ["a"]
        self.assertEqual(canonical_dispatch_issue(context, ["b"]), "clean_repair_required")
        context.repairs = []
        context.scheduling["repair"] = ["a"]
        self.assertEqual(canonical_dispatch_issue(context, ["b"]), "clean_repair_required")
        context.completion = {"completion_supported": True}
        self.assertEqual(canonical_dispatch_issue(context, ["b"]), "goal_already_satisfied")

    def test_rejects_history_drift(self):
        scene = canonical_fixture(0, "medium")
        reports = canonical_reviewed_rows(scene)
        episode, turns, _, status = build_canonical_episode(scene, reports)
        self.assertEqual(status["status"], "accepted")
        broken = deepcopy(turns)
        broken[1]["input"]["subtask_history"] = "future report"
        with self.assertRaisesRegex(ValueError, "trusted_reward_history_mismatch"):
            replay_canonical_decisions(scene, episode, broken, reports, model_alias="model_1")

    def test_wide_independent_frontier_has_exact_optimum(self):
        options = [{"task_id": str(i), "descendants": [], "priority": 0.5,
                    "evidence_units": [str(i)]} for i in range(10)]
        self.assertEqual(_legal_optima(options, 10), (10, 5.0, 10))


if __name__ == "__main__":
    unittest.main()
