"""Trusted pre-action replay tests over current Task Plans, no remote LLM."""
from copy import deepcopy
import unittest

from environment.data_export.canonical_reward_replay import replay_canonical_decisions
from environment.tests.task_fixtures import current_scene
from environment.tests.task_construction.test_question_pipeline import accepted_reports
from environment.trajectory_synthesis.main.trajectory_builder import build_episode
from environment.evidence_intervention.rewards.orchestration_reward import score_decision, _legal_optima


class TrustedRewardReplayTests(unittest.TestCase):
    def test_all_ready_goals_and_completion_are_scored_before_action(self):
        for ordinal in range(4):
            with self.subTest(ordinal=ordinal):
                scene = current_scene(ordinal, "medium" if ordinal % 2 == 0 else "hard")
                reports = accepted_reports(scene)
                episode, turns, _, status = build_episode(
                    scene, reports, freeze_dispatch=True, max_attempts=16,
                )
                self.assertEqual(status["status"], "accepted")
                states, claims = replay_canonical_decisions(
                    scene, episode, turns, reports, model_alias="model_1",
                )
                case = "clean:" + scene["task_id"]
                tasks = {t["task_id"]: t for t in scene["macro_graph"]["tasks"]}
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
                                    if tid not in done and set(task["depends_on"]) <= done}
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

    def test_rejects_history_drift(self):
        scene = current_scene(0, "medium")
        reports = accepted_reports(scene)
        episode, turns, _, _ = build_episode(scene, reports, freeze_dispatch=True)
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
