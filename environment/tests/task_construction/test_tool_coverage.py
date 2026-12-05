"""Actual tool assignments, not prompt mentions or teacher availability."""
import unittest
from environment.tool_coverage import counts_by_tool, canonical_tool_coverage


class ToolCoverageTests(unittest.TestCase):
    def test_task_and_decision_counts_distinct_and_zero_filled(self):
        a = {"action": "delegate_task", "params": {"tasks": [
            {"tools": ["ExecuteCodeAction", "GoogleSearchAction"]},
            {"tools": ["ExecuteCodeAction"]}]}}
        b = {"action": "complete", "reasoning": "ExecuteCodeAction is available"}
        report = counts_by_tool([a, b])
        self.assertEqual(report["delegated_tasks"], 2)
        self.assertEqual(report["assignments_by_tool"]["ExecuteCodeAction"], 2)
        self.assertEqual(report["decisions_by_tool"]["ExecuteCodeAction"], 1)
        self.assertEqual(report["assignments_by_tool"]["VideoAnalysisAction"], 0)

    def test_canonical_missing_specialist_is_detected_per_scene(self):
        scenes = [{"task_id": sid, "macro_graph": {"tasks": [{"required_tools": ["ExecuteCodeAction"]}]}}
                  for sid in ("a", "b")]
        a = {"action": "delegate_task", "params": {"tasks": [{"tools": ["ExecuteCodeAction"]}]}}
        rows = [{"source": "canonical", "scene_id": "a", "reference_action": a},
                {"source": "goal_disrupting", "scene_id": "b", "reference_action": a}]
        report = canonical_tool_coverage(scenes, rows)
        self.assertEqual(report["canonical_dispatch_mismatch_count"], 1)
        self.assertEqual(report["canonical_dispatch_mismatches"], [
            {"scene_id": "b", "missing": {"ExecuteCodeAction": 1}, "extra": {}}])
        rows[1]["source"] = "canonical"
        self.assertEqual(canonical_tool_coverage(scenes, rows)["canonical_dispatch_mismatch_count"], 0)
