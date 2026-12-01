"""Goal completion must follow public operands, not a successful guess."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from environment.tests.untrusted.test_joint_evidence import report, task
from environment.tests.untrusted.test_untrusted_decisions import journal, trial
from environment.untrusted.inspection.goal_assessment import (
    terminal_derivation, completion_template,
)
from environment.untrusted.inspection.joint_evidence import joint_witness
from environment.untrusted.scenario.single_turn_selection import select_single_turn_candidates
from environment.untrusted.rewards.decision_reward_state import capture_decision_state
from environment.untrusted.decision_reward_replay import replay_reward_states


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
        module = "environment.untrusted.decision_reward_replay"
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
