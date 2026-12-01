"""Recovery diagnostics execute real attempts without promoting future labels."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

from environment.tests.untrusted_fixtures import sample
from environment.untrusted.runtime.faults import Fault
from environment.untrusted.trajectory_builder import build_faulted_decision
from environment.untrusted.decision_reward_replay import replay_reward_states
from environment.untrusted.recovery_continuation import (
    simulate_recovery_continuation, alternative_recheck_batches,
)


class RecoveryContinuationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene, cls.reports, cls.clean = sample(0)

    def test_retry_executes_success_and_failure_on_isolated_states(self):
        tid = self.scene["macro_graph"]["reference_waves"][0][0]
        episode, _, audit = build_faulted_decision(
            self.scene, self.reports, self.clean, branch_round=2,
            faults=[Fault(tid, "missing")],
        )
        before = deepcopy((episode, audit))
        original = replay_reward_states(self.scene, episode, audit)
        result = simulate_recovery_continuation(self.scene, episode, audit)
        self.assertEqual(result["status"], "simulated")
        self.assertEqual(result["release_policy"], "diagnostic_only")
        reference = result["branches"]["reference"]
        failed = result["branches"]["missing_retry"]
        self.assertEqual(reference["attempt_versions"][tid], [1, 2])
        self.assertEqual(failed["attempt_versions"][tid], [1, 2])
        slot = reference["task_ids"].index(tid)
        self.assertEqual(reference["returned"][slot]["finish_result"]["status"], "done")
        self.assertIsNone(failed["returned"][slot]["finish_result"])
        self.assertNotIn(tid, reference["next"]["remaining_repairs"])
        self.assertIn(tid, failed["next"]["remaining_repairs"])
        self.assertEqual(failed["next"]["status"], "unresolved_repair_budget")
        self.assertEqual((episode, audit), before)
        self.assertEqual(replay_reward_states(self.scene, episode, audit), original)
        self.assertEqual(result, simulate_recovery_continuation(self.scene, episode, audit))

    def test_budget_prevents_execution(self):
        tid = self.scene["macro_graph"]["reference_waves"][0][0]
        episode, _, audit = build_faulted_decision(
            self.scene, self.reports, self.clean, branch_round=2,
            faults=[Fault(tid, "missing")],
        )
        result = simulate_recovery_continuation(self.scene, episode, audit, max_cost=0)
        self.assertEqual(result["branches"]["reference"]["status"], "execution_budget_exhausted")
        self.assertEqual(result["branches"]["reference"]["returned"], [])
        self.assertIsNone(result["branches"]["reference"]["next"])

    def test_alternative_requires_current_dispute_and_legal_distinct_sources(self):
        event = {"compared_parent_tasks": ["a", "b"]}
        state = SimpleNamespace(active_public_conflicts=lambda: [event])
        options = [{"task_id": tid, "kind": "repair", "operation": "verify_conflicting_evidence",
                    "source_ids": [source]} for tid, source in (("a", "source_a"), ("b", "source_b"))]
        snapshot = {"actionable": options}
        self.assertEqual(alternative_recheck_batches(state, snapshot, ["a", "b"]), [["a"], ["b"]])
        self.assertEqual(alternative_recheck_batches(state, snapshot, ["a"]), [["b"]])
        self.assertEqual(alternative_recheck_batches(state, snapshot, ["c"]), [])
        self.assertEqual(alternative_recheck_batches(state, {"actionable": options[:1]}, ["a"]), [])
        options[1]["source_ids"] = ["source_a"]
        self.assertEqual(alternative_recheck_batches(state, snapshot, ["a"]), [])
