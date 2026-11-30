import json
import unittest
from copy import deepcopy

from environment.data_export.pilot_quality import maximum_legal_width, summarize
from environment.data_export.decision_thinking import author_one, thinking_issues
from environment.decision_supervision import task_progress
from environment.tests.test_decision_supervision import fixture


class Fake:
    def __init__(self, reply):
        self.reply = reply
        self.requests = []
    def complete_json(self, system, payload, *, response_schema=None):
        self.requests.append(json.loads(payload))
        return deepcopy(self.reply)


class PilotQualityTests(unittest.TestCase):
    def test_width(self):
        options = [{"task_id": "a", "descendants": ["b", "c"]},
                   {"task_id": "b", "descendants": []},
                   {"task_id": "c", "descendants": []}]
        self.assertEqual(maximum_legal_width(options, 3), 2)
        self.assertEqual(maximum_legal_width(options, 1), 1)
        self.assertEqual(maximum_legal_width([], 3), 0)

    def test_audit_fixture(self):
        scene, decision, label = fixture()
        report = summarize([decision], [label], [scene])
        self.assertEqual(report["decision_count"], 1)
        self.assertEqual(report["statistics"]["clean_max_legal_width"], {1: 1})

    def test_analysis_private_isolation_and_review(self):
        _, decision, _ = fixture()
        row = {**decision, "state_type": "initial_planning",
               "eligible_by_deterministic_checks": True,
               "gold_answer": "PRIVATE_ONLY"}
        thinking = "The question asks for a midpoint, so first obtain the necessary dates."
        author = Fake({"thinking": thinking})
        critic = Fake({"verdict": "pass", "grounded": True,
                       "action_aligned": True, "issues": []})
        before = deepcopy(row)
        out = author_one(row, author, critic)
        self.assertEqual(out["status"], "accepted")
        self.assertEqual(row, before)
        self.assertNotIn("PRIVATE_ONLY", json.dumps(author.requests + critic.requests))
        self.assertEqual(out["thinking"], thinking)
        reject = Fake({"verdict": "pass", "grounded": True,
                       "action_aligned": False, "issues": []})
        self.assertEqual(author_one(row, author, reject, max_revisions=0)["status"], "rejected")
        self.assertTrue(thinking_issues(row["reference_action"]["reasoning"], row["reference_action"]))
        row["eligible_by_deterministic_checks"] = False
        self.assertEqual(author_one(row, author, critic)["status"], "skipped_reference_review")

    def test_unparsed_does_not_assert_missing(self):
        scene, _, _ = fixture()
        report = {"finish_result": {"status": "done", "result": "Reported date."}}
        item = task_progress(scene, {"a": report}, ["b"])["received_handoffs"][0]
        self.assertEqual(item["unparsed_or_unobserved_requested_fields"], ["date_a"])
        self.assertTrue(item["nonempty_result"])
        self.assertEqual(item["explicit_reported_claims"], [])
