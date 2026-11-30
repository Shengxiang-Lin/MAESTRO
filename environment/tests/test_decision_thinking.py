"""Structured Thinking has no LLM and never copies hidden evaluator values."""
from copy import deepcopy
import json
import unittest

from environment.data_export.decision_thinking import construct, public_reports


def example(round_number=2):
    question = "Find the relevant date and report the result."
    history = (
        '[Attempt 1] 🔄 Parallel Batch (1 subtasks)\n'
        '  [1] ✅ done | Model: model_1 | Steps: 2/30\n'
        '  ├─ Task: Read source_a; return case_id and date_a.\n'
        '  ├─ Result: "[{"values":{"case_id":"Dossier-ABC123","date_a":"2025-03-01"},"source_fact_refs":[]}]"\n'
        '  └─ Summary: Retrieved one record.\n\n---\nSummary: 1/1 subtasks done'
    ) if round_number > 1 else "No subtasks completed yet."
    prompt = [{"role": "user", "content": "==== QUESTION ====\n" + question
               + "\n==== SUBTASK HISTORY ====\n" + history
               + "\n==== AVAILABLE TOOLS (for SubAgents) ====\nSearch."}]
    action = {"action": "delegate_task", "reasoning": "Obtain the required date to answer the question.",
              "params": {"tasks": [{"task_instruction": "Return date_a from source_a.",
                                     "context": "Use the requested date_a.", "model": "model_1",
                                     "tools": []}]}}
    row = {"decision_id": "d", "scene_id": "s", "case_id": "c", "source": "clean",
           "decision_round": round_number, "state_type": "normal_progression" if round_number > 1 else "initial_planning",
           "prompt": prompt, "reference_action": action, "eligible_by_deterministic_checks": True}
    state = {"decision_round": round_number, "scorable": True, "can_complete": False,
             "expected_completion_answer": "HIDDEN_GOLD", "actionable": [
                 {"task_id": "work_M2", "operation": "retrieve_required_evidence",
                  "kind": "new", "target_fields": ["date_a"], "source_ids": ["source_a"],
                  "tools": [], "model": "model_1", "descendants": ["work_M99"],
                  "required_parent_fields": {"work_M1": ["date_a"]} if round_number > 1 else {}}]}
    label = {k: deepcopy(row[k]) for k in ("decision_id", "scene_id", "case_id", "reference_action")}
    label["reward_state"] = state
    snapshot = {"task_id": "s", "round_sample_id": "c", "main_can_act_from_round": round_number,
                "claim_nodes": [{"claim_id": "hidden_id", "report_task_id": "work_M1",
                                 "observed_in_round": 1, "subject": "Dossier-ABC123",
                                 "attribute": "date_a", "valid_scope": "same_record",
                                 "value": "2025-03-01", "surface": "result",
                                 "source_id": "source_a", "answer_supporting_subject_private": True}],
                "claim_relations": []} if round_number > 1 else None
    return row, label, snapshot


class StructuredThinkingTests(unittest.TestCase):
    def test_report_anchor_and_private_isolation(self):
        row, label, snap = example()
        before = deepcopy((row, label, snap))
        result = construct(row, label, snap)
        self.assertEqual(result["status"], "constructed")
        self.assertIn("Round 1, report 1 result reports", result["thinking"])
        self.assertIn("2025-03-01", result["thinking"])
        self.assertIn("Input dependencies: date_a", result["thinking"])
        self.assertEqual(result["diagnostics"]["emitted_claims"], 1)
        for value in ("work_M1", "work_M2", "work_M99", "hidden_id", "HIDDEN_GOLD"):
            self.assertNotIn(value, result["thinking"])
        self.assertEqual((row, label, snap), before)
        self.assertEqual(result, construct(row, label, snap))

    def test_snapshot_value_without_public_anchor_is_not_emitted(self):
        row, label, snap = example()
        snap["claim_nodes"][0]["value"] = "SECRET_VALUE"
        result = construct(row, label, snap)
        self.assertEqual(result["status"], "constructed")
        self.assertNotIn("SECRET_VALUE", result["thinking"])
        self.assertEqual(result["diagnostics"]["anchored_claims"], 0)
        self.assertNotIn("missing date", result["thinking"])

    def test_initial_and_completion(self):
        row, label, snap = example(1)
        result = construct(row, label, snap)
        self.assertIn("no Sub-Agent reports yet", result["thinking"])
        self.assertEqual(result["diagnostics"]["anchored_claims"], 0)
        row, label, snap = example()
        row["state_type"] = "completion"
        action = {"action": "complete", "reasoning": "The returned date answers the question.",
                  "params": {"answer": "2025-03-01"}}
        row["reference_action"] = action
        label["reference_action"] = deepcopy(action)
        label["reward_state"].update(can_complete=True, expected_completion_answer="2025-03-01")
        result = construct(row, label, snap)
        self.assertEqual(result["status"], "constructed")
        self.assertIn("Completion:", result["thinking"])
        label["reward_state"]["expected_completion_answer"] = "HIDDEN_GOLD"
        self.assertEqual(construct(row, label, snap)["status"], "requires_review")

    def test_untrusted_conflict_requires_both_anchors(self):
        row, label, snap = example()
        row.update(source="untrusted", state_type="untrusted_decision")
        row["prompt"][0]["content"] = row["prompt"][0]["content"].replace(
            "Retrieved one record.", 'Dossier-ABC123: date_a = "2025-03-02"')
        action = row["reference_action"]
        action["reasoning"] = "The two reported dates disagree; recheck the date before using it."
        task = action["params"]["tasks"][0]
        task["task_instruction"] = "Verify date_a from source_a."
        task["context"] += " Current evidence need: Reconcile the reported dates."
        label["reference_action"] = deepcopy(action)
        opt = label["reward_state"]["actionable"][0]
        opt.update(operation="verify_conflicting_evidence", kind="repair", task_id="work_M1")
        node = deepcopy(snap["claim_nodes"][0])
        node.update(claim_id="other", value="2025-03-02", surface="summary")
        snap["claim_nodes"].append(node)
        snap["claim_relations"] = [{"from": "hidden_id", "to": "other", "relation": "same_report_conflict"}]
        result = construct(row, label, snap)
        self.assertEqual(result["status"], "constructed")
        self.assertIn("Verification focus:", result["thinking"])
        self.assertIn("disagreement unresolved", result["thinking"])
        self.assertEqual(result["diagnostics"]["emitted_conflict_pairs"], 1)
        snap["claim_nodes"][1]["value"] = "2025-03-03"
        result = construct(row, label, snap)
        self.assertEqual(result["diagnostics"]["emitted_conflict_pairs"], 0)
        self.assertNotIn("2025-03-03", result["thinking"])

    def test_ineligible_or_unsafe_reasoning_never_publishes(self):
        row, label, snap = example()
        row["eligible_by_deterministic_checks"] = False
        self.assertEqual(construct(row, label, snap)["status"], "requires_review")
        row["eligible_by_deterministic_checks"] = True
        row["reference_action"]["reasoning"] = "The previous review noted a new finding."
        label["reference_action"] = deepcopy(row["reference_action"])
        self.assertEqual(construct(row, label, snap)["reason"], "unsafe_existing_assessment")
        row, label, snap = example()
        snap["claim_nodes"][0]["observed_in_round"] = 2
        with self.assertRaisesRegex(ValueError, "future_claim"):
            construct(row, label, snap)


if __name__ == "__main__":
    unittest.main()
