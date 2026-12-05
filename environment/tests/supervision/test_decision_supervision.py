"""Task-aware teacher context and full-decision view invariants."""
import unittest
from copy import deepcopy

from environment.decision_supervision import task_progress, author_context, action_surface_issues
from environment.data_export.decision_supervision import build, compact_rows


def fixture():
    scene = {
        "task_id": "s", "question": "Find the event and calculate its date midpoint.",
        "problem_spec": {"macro_plan": {"goal_spec": {"output_spec": {
            "bindings": {"answer": "midpoint_date"}}}}, "sources": []},
        "world": {"sources": {}},
        "macro_graph": {"tasks": [
            {"task_id": "a", "source_ids": [], "depends_on": [],
             "outputs": {"typed_relation": ["date_a"]}, "operator_chain": []},
            {"task_id": "b", "source_ids": [], "depends_on": ["a"],
             "outputs": {"typed_relation": ["answer"]}, "operator_chain": []},
        ]},
        "gold_answer": [{"answer": "PRIVATE_ANSWER"}],
    }
    action = {"action": "delegate_task", "reasoning": "Retrieve the first date.",
              "params": {"tasks": [{"task_instruction": "Return date_a.",
                                     "context": "From question.", "model": "model_1",
                                     "tools": []}]}}
    option = {"task_id": "a", "target_fields": ["date_a"], "source_ids": [],
              "tools": [], "model": "model_1", "descendants": ["b"],
              "operation": "retrieve_required_evidence"}
    decision = {"decision_id": "d1", "scene_id": "s", "case_id": "clean:s",
                "source": "clean", "decision_round": 1,
                "prompt": [{"role": "user", "content": scene["question"]}],
                "visible_state": {"subtask_history": ""},
                "reference_action": action}
    label = {k: deepcopy(decision[k]) for k in
             ("decision_id", "scene_id", "case_id", "reference_action")}
    label["reward_state"] = {"decision_round": 1, "scorable": True,
                             "max_parallel_tasks": 1, "can_complete": False,
                             "actionable": [option]}
    return scene, decision, label


class DecisionSupervisionTests(unittest.TestCase):
    def test_progress_is_teacher_only_and_no_gold(self):
        scene, decision, label = fixture()
        first = task_progress(scene, {}, ["a"])
        self.assertEqual(first["version"], "maestro.decision_progress.v1")
        self.assertFalse(first["has_prior_feedback"])
        self.assertEqual(first["original_output_requirements"], ["midpoint_date"])
        self.assertNotIn("PRIVATE_ANSWER", author_context("Original", first))
        later = task_progress(scene, {"a": {
            "finish_result": {"status": "done", "result": "Reported date."}}},
            ["b"])
        self.assertEqual(later["version"], first["version"])
        self.assertEqual(later["current_investigations"][0]["prerequisite_fields"],
                         [["date_a"]])
        self.assertTrue(later["received_handoffs"][0]["nonempty_result"])

    def test_full_pool_preserves_nonliteral_completion(self):
        scene, d1, l1 = fixture()
        d2 = deepcopy(d1)
        d2.update(decision_id="d2", decision_round=2,
                  visible_state={"subtask_history": "Date A and date B delivered."},
                  reference_action={"action": "complete", "reasoning": "Compute midpoint.",
                                    "params": {"answer": "2001-03-05"}})
        l2 = {k: deepcopy(d2[k]) for k in
              ("decision_id", "scene_id", "case_id", "reference_action")}
        l2["reward_state"] = {"decision_round": 2, "scorable": True,
                              "can_complete": True, "expected_completion_answer": "2001-03-05"}
        rows, report = build([d1, d2], [l1, l2], [scene])
        self.assertEqual(report["eligible_by_deterministic_checks"], 2)
        self.assertEqual(report["statistics"]["completion_answer_literal"], {"False": 1})
        self.assertEqual(rows[0]["prompt"], d1["prompt"])
        self.assertEqual(rows[1]["reference_action"], d2["reference_action"])
        self.assertNotIn("reward_state", rows[1])
        self.assertNotIn("gold_answer", rows[1])
        compact = compact_rows(rows)
        self.assertEqual(len(compact), 2)
        for row, metadata in zip(rows, compact):
            self.assertEqual(metadata, {k: v for k, v in row.items()
                                       if k not in {"prompt", "reference_action"}})
            self.assertNotIn("prompt", metadata)
            self.assertNotIn("reference_action", metadata)

    def test_coverage_reports_missing_or_retired_tool_contract(self):
        for version in (None, "retired.execution_tools"):
            with self.subTest(version=version):
                scene, decision, label = fixture()
                if version is not None:
                    scene["problem_spec"]["evidence_tool_contract_version"] = version
                rows, report = build([decision], [label], [scene])
                self.assertEqual(len(rows), 1)
                self.assertEqual(report["graph_contract_issues"],
                                 {"evidence_tool_contract_version_mismatch": 1})
                self.assertEqual(report["graph_statistics"]["contract_versions"],
                                 {version or "legacy_or_missing": 1})

    def test_invalid_tool_and_extra_keys_flagged(self):
        scene, decision, label = fixture()
        bad = deepcopy(decision["reference_action"])
        bad["params"]["tasks"][0]["tools"] = ["InventedTool"]
        self.assertTrue(action_surface_issues(bad))
        bad["params"]["tasks_only"] = True
        self.assertIn("invalid_delegate_params", action_surface_issues(bad))
        decision["reference_action"] = bad
        label["reference_action"] = deepcopy(bad)
        rows, report = build([decision], [label], [scene])
        self.assertEqual(len(rows), 1)
        self.assertEqual(report["requires_review"], 1)
        self.assertFalse(rows[0]["eligible_by_deterministic_checks"])
