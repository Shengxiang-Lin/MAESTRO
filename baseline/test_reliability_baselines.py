"""CPU/offline contract checks for two advisory modules (no API and no model weights)."""
from __future__ import annotations

import asyncio
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from reliability_core import load_reviewer, normalize_review, public_reports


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

    def test_public_history_and_normalizer(self):
        self.assertEqual([x["id"] for x in self.reports],
                         ["r1.1", "r2.1", "r2.2"])
        self.assertEqual(self.reports[0]["result"], "April 2")
        result = normalize_review({"evidence": [
            {"report_id": "r1.1", "risk": 2, "reason": "high"},
            {"report_id": "oracle", "risk": 0, "reason": "bad"}],
            "suggestions": []}, self.reports)
        self.assertEqual(len(result["evidence"]), 1)
        self.assertEqual(result["evidence"][0]["risk"], 1.0)

    def test_propagation(self):
        meth = load_reviewer("propuq-mas")
        result = asyncio.run(meth(
            reports=self.reports, llm=None, options={
                "local_uncertainty": {"r1.1": 0.5, "r2.1": 0.2, "r2.2": 0.1},
                "edges": [{"parent": "r1.1", "child": "r2.1", "uptake": 0.5}]}))
        values = {x["report_id"]: x["risk"] for x in result["evidence"]}
        self.assertAlmostEqual(values["r2.1"], 0.4)
        self.assertEqual(result["details"]["estimator"], "provided")

    def test_a_trust_fails_without_whitebox(self):
        with self.assertRaises(ValueError):
            asyncio.run(load_reviewer("a-trust")(
                reports=self.reports, llm=None, options={}))


if __name__ == "__main__":
    unittest.main()
