"""Recovery diagnostics execute real attempts without promoting future labels."""
from copy import deepcopy
from types import SimpleNamespace
import unittest

from environment.tests.task_fixtures import canonical_sample
from environment.evidence_intervention.runtime.faults import Fault
from environment.evidence_intervention.trajectory_builder import build_faulted_decision
from environment.evidence_intervention.decision_reward_replay import replay_reward_states
from environment.evidence_intervention.recovery_continuation import (
    simulate_recovery_continuation, alternative_recheck_batches,
)


class RecoveryContinuationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene, cls.reports, cls.clean = canonical_sample(0)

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

    def test_next_completion_uses_shared_typed_context(self):
        from environment.tests.evidence_intervention.test_decision_context import received_state
        from environment.evidence_semantics.decision import analyze_decision
        from environment.evidence_intervention.rewards.decision_reward_state import capture_context
        from environment.evidence_intervention.recovery_continuation import _next_contract

        state = received_state()
        state.scene["public"] = {"available_source_descriptions": []}
        context = analyze_decision(state, max_retries=1)
        self.assertEqual(context.completion["derived_answer"], "second")
        expected = capture_context(state, context, round_number=2,
                                   max_parallel_tasks=4, catalog={}, model_alias="model_1")
        kwargs = dict(rnd=2, max_parallel_tasks=4, max_retries=1,
                      model_alias="model_1", max_cost=80)
        before = deepcopy(state.audit())
        result = _next_contract(state, **kwargs)
        self.assertEqual(result["status"], "completion_supported")
        self.assertEqual(result["action"], {"action": "complete", "params": {"answer": "second"}})
        self.assertEqual(result["reward_state"], expected)
        self.assertEqual(state.audit(), before)
        self.assertNotIn("t", state.current)
        # Changing the private answer can veto, but cannot supply a new answer.
        state.scene["gold_answer"] = [{"answer": "first"}]
        rejected = _next_contract(state, **kwargs)
        self.assertEqual(rejected["status"], "public_goal_private_admission_failed")
        self.assertIsNone(rejected["action"])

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


    def test_native_next_contract_and_reviewed_candidate(self):
        from unittest.mock import patch
        from environment.evidence_intervention.recovery_review import review_recovery_continuation
        from environment.evidence_intervention.state_machine import deterministic_report
        from environment.trajectory_synthesis.main.action.assignment import proposed_template_action

        tid = self.scene["macro_graph"]["reference_waves"][0][0]
        episode, _, audit = build_faulted_decision(
            self.scene, self.reports, self.clean, branch_round=2,
            faults=[Fault(tid, "missing")],
        )
        before = deepcopy((episode, audit))
        result = simulate_recovery_continuation(self.scene, episode, audit)
        branch = result["branches"]["reference"]
        action = branch["next"]["action"]
        self.assertEqual(action["action"], "delegate_task")
        self.assertTrue(all(set(t) == {"task_instruction", "context", "model", "tools"}
                            for t in action["params"]["tasks"]))
        def report_review(task, attempt, *, instruction, model_alias, **kwargs):
            return deterministic_report(task, attempt, instruction=instruction,
                                        model_alias=model_alias), {"status": "accepted", "mode": "llm_reviewed",
                                                                  "actual_workproduct_immutable": True}
        def main_review(*, assignments, prompt, **kwargs):
            self.assertIn("[Attempt 2]", prompt)
            return proposed_template_action(assignments), {
                "status": "accepted", "mode": "llm_reviewed_contract_frozen"}
        module = "environment.evidence_intervention.recovery_review"
        # Mock the external review boundary, not execution, history rendering,
        # reward binding or the deterministic Thinking constructor.
        with (
            patch(module + "._reviewed_report", side_effect=report_review),
            patch(module + ".author_evidence_reasoning", side_effect=main_review),
            patch(module + ".reasoning_evidence_issues", return_value=[]),
            patch(module + ".reasoning_action_issues", return_value=[]),
            patch(module + ".visible_history_reasoning_issues", return_value=[]),
            patch(module + ".reasoning_source_attribution_issues", return_value=[]),
        ):
            candidate = review_recovery_continuation(
                self.scene, episode, audit, parent_case_id="sample-fork",
                author=object(), critic=object(), report_author=object(),
                report_critic=object(), sub_model="qwen3-8b")
        self.assertEqual(candidate["status"], "reviewed", candidate.get("reason"))
        self.assertEqual(candidate["decision_round"], 3)
        self.assertEqual(candidate["decision"]["source"], "goal_disrupting")
        self.assertEqual(candidate["thinking"]["source"], "goal_disrupting")
        self.assertEqual(candidate["decision"]["case_id"], "sample-fork:recovery:reference")
        self.assertEqual(candidate["claim_snapshot"]["main_can_act_from_round"], 3)
        self.assertEqual(candidate["label"]["reward_state"]["decision_round"], 3)
        self.assertEqual(candidate["release_policy"], "reviewed_candidate_not_auto_promoted")
        self.assertEqual((episode, audit), before)
        self.assertEqual(len(candidate["executed_history"]), 2)
        self.assertEqual(candidate["executed_history"][-1]["result"]["subtask_results"],
                         branch["returned"])

        from train_maestro.evidence.recovery import validate_candidate
        # The SFT admission must replay the original exact prefix and the
        # new returned batch, not accept the stored Thinking blindly.
        parent = {"case_id": "sample-fork", "scene_id": self.scene["task_id"],
                  "source": "goal_disrupting",
                  "intervention": {"episode": episode},
                  "recovery": {"decision_accepted": True}}
        journal = {"status": "single_turn_accepted", "round_sample_id": "sample-fork",
                   "episode": episode, "private_audit": audit}
        label = {"reward_state": replay_reward_states(self.scene, episode, audit)[0]}
        rendering = {"max_attempts": 16, "sub_model": "qwen3-8b", "model_alias": "model_1"}
        limits = {"max_cost": 80, "max_rounds": 16}
        args = (self.scene, parent, journal, label, rendering, limits)
        admitted = validate_candidate(candidate, *args)
        if candidate["thinking"]["status"] == "constructed":
            self.assertEqual(admitted["state_type"], "recovery_continuation")
            self.assertEqual(admitted["source"], "goal_disrupting")
            self.assertEqual(admitted["prompt"], candidate["decision"]["prompt"])
            self.assertEqual(admitted["action"], candidate["decision"]["reference_action"])
        else:
            self.assertIsNone(admitted)
        retired = deepcopy(candidate)
        retired["decision"]["source"] = "untrusted"
        with self.assertRaisesRegex(ValueError, "candidate_identity_mismatch"):
            validate_candidate(retired, *args)
        for key, error in (("prompt", "public_prompt_drift"), ("thinking", "thinking_drift"),
                           ("reward", "next_reward_mismatch"), ("prefix", "received_prefix_changed")):
            tampered = deepcopy(candidate)
            if key == "prompt":
                tampered["decision"]["prompt"][0]["content"] += " invented future feedback"
            elif key == "thinking":
                tampered["thinking"]["thinking"] = "unsupported"
            elif key == "reward":
                tampered["label"]["reward_state"]["decision_round"] += 1
            else:
                tampered["executed_history"][0]["reasoning"] += "changed"
            with self.assertRaisesRegex(ValueError, error):
                validate_candidate(tampered, *args)

    
    def test_recovery_report_review_fails_closed_on_fallback_or_changed_citations(self):
        from unittest.mock import patch
        from environment.evidence_intervention.recovery_review import _reviewed_report
        from environment.evidence_intervention.state_machine import ExecutionState, deterministic_report
        from environment.evidence_semantics.report_surface import render_records
        from environment.task_construction.execution.program_ir import relation_rows

        tid = self.scene["macro_graph"]["reference_waves"][0][0]
        state = ExecutionState(self.scene, {})
        attempt = state.register(tid)
        task = state.tasks[tid]
        report = deterministic_report(task, attempt, instruction="Read assigned records.",
                                      model_alias="model_1")
        kwargs = dict(instruction="Read assigned records.", model_alias="model_1",
                      author=object(), critic=object(), max_revisions=0)
        module = "environment.evidence_intervention.recovery_review.naturalize_report"
        with patch(module, return_value=(report, {"status": "fallback", "mode": "grounded_template_fallback"})):
            with self.assertRaisesRegex(ValueError, "feedback_not_reviewed"):
                _reviewed_report(task, attempt, **kwargs)
        rows = relation_rows(attempt.product)
        self.assertTrue(rows)
        rows[0]["source_fact_refs"] = []
        altered = deepcopy(report)
        altered["finish_result"]["result"] = render_records(rows)
        accepted = {"status": "accepted", "mode": "llm_reviewed",
                    "actual_workproduct_immutable": True}
        with patch(module, return_value=(altered, accepted)):
            with self.assertRaisesRegex(ValueError, "feedback_value_drift"):
                _reviewed_report(task, attempt, **kwargs)
