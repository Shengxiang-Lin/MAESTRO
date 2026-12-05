import unittest

from environment.data_export.supervision_view import maximum_legal_width, summarize
from environment.supervision.task_progress import task_progress
from environment.tests.supervision.test_decision_supervision import fixture


class SupervisionQualityTests(unittest.TestCase):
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
        self.assertEqual(report["statistics"]["canonical_max_legal_width"], {1: 1})
        self.assertNotIn("clean_max_legal_width", report["statistics"])

    def test_unparsed_does_not_assert_missing(self):
        scene, _, _ = fixture()
        report = {"finish_result": {"status": "done", "result": "Reported date."}}
        item = task_progress(scene, {"a": report}, ["b"])["received_handoffs"][0]
        self.assertEqual(item["unparsed_or_unobserved_requested_fields"], ["date_a"])
        self.assertTrue(item["nonempty_result"])
        self.assertEqual(item["explicit_reported_claims"], [])
