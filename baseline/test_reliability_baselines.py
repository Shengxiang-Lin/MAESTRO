"""CPU/offline contract checks for shared visible report extraction (no API and no model weights)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reliability_core import public_reports


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.reports = public_reports([
            {"attempt": 1, "status": "done", "instruction": "Find date",
             "model": "worker", "result": "April 2", "summary": "Date April 2"},
            {"attempt": 2, "is_parallel_batch": True, "subtask_results": [
                {"status": "done", "instruction": "Check date", "model": "worker",
                 "result": "April 3", "summary": "Date April 3"},
                {"status": "partial", "instruction": "Find source",
                 "model": "worker", "result": "-", "summary": "No source"}]},
        ])

    def test_public_history(self):
        self.assertEqual([x["id"] for x in self.reports],
                         ["r1.1", "r2.1", "r2.2"])
        self.assertEqual(self.reports[0]["result"], "April 2")
        self.assertEqual(self.reports[1]["attempt"], 2)
        self.assertEqual(self.reports[2]["status"], "partial")
        self.assertEqual(self.reports[2]["task"], "Find source")

    def test_empty_history(self):
        self.assertEqual(public_reports([]), [])

    def test_only_public_fields(self):
        report = public_reports([{"attempt": 1, "status": "done",
                                  "result": "visible", "oracle": "hidden",
                                  "private_trace": "hidden"}])[0]
        self.assertNotIn("oracle", report)
        self.assertNotIn("private_trace", report)
        self.assertEqual(report["result"], "visible")


if __name__ == "__main__":
    unittest.main()
