"""Offline regression tests for real O1 parsing and critic retry behavior."""
import asyncio
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE.parent.parent, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from critic import initialize, review, check_answer, CriticOutputError
from ledger import EvidenceLedger


class FakeLLM:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.prompts = []

    async def __call__(self, prompt):
        self.prompts.append(prompt)
        return self.responses.pop(0)


NEEDS = {"needs": [{"id": "n1", "description": "date", "blocking": True,
                    "depends_on": []}]}
VALID = json.dumps(NEEDS)


class CriticTests(unittest.TestCase):
    def state(self):
        ledger = EvidenceLedger()
        ledger.add_needs(NEEDS["needs"])
        return ledger.view()

    def test_o1_parser_accepts_prose_fences_and_extra_data(self):
        for raw in ("Here is the JSON:\n" + VALID, VALID + "\nDone.",
                    "```json\n" + VALID + "\n```", VALID + "\n" + VALID):
            with self.subTest(raw=raw):
                llm = FakeLLM(raw)
                self.assertEqual(asyncio.run(initialize(llm, "date?", [])), NEEDS)
                self.assertEqual(len(llm.prompts), 1)

    def test_invalid_json_retries(self):
        llm = FakeLLM("not JSON", VALID)
        with self.assertLogs("critic", level="WARNING") as logs:
            self.assertEqual(asyncio.run(initialize(llm, "date?", [])), NEEDS)
        self.assertIn("raw='not JSON'", logs.output[0])
        self.assertIn("FORMAT RETRY", llm.prompts[1])

    def test_initializer_schema_retries(self):
        llm = FakeLLM('{"needs":[]}', '{"needs":[{"id":"x","description":"x",'
                      '"depends_on":["unknown"]}]}', VALID)
        with self.assertLogs("critic", level="WARNING"):
            self.assertEqual(asyncio.run(initialize(llm, "date?", [])), NEEDS)
        self.assertEqual(len(llm.prompts), 3)

    def test_review_unknown_report_retries_and_preserves_state(self):
        state = self.state()
        def delta(report):
            return json.dumps({"updates": [{"need_id":"n1", "report_id":report,
                "verdict":"sufficient", "value":"2024", "quote":"2024"}]})
        llm = FakeLLM(delta("future"), delta("r1.1"))
        with self.assertLogs("critic", level="WARNING"):
            result = asyncio.run(review(llm, "date?", state,
                                        [{"id":"r1.1", "result":"2024"}]))
        self.assertEqual(result["updates"][0]["report_id"], "r1.1")
        self.assertEqual(state["facts"], {})
        self.assertEqual(state["evidence"], [])

    def test_review_does_not_retry_semantic_rejection(self):
        llm = FakeLLM(json.dumps({"updates": [{"need_id":"n1", "report_id":"r1.1",
            "verdict":"sufficient", "value":"2024", "quote":"invented quote"}]}))
        asyncio.run(review(llm, "date?", self.state(), [{"id":"r1.1", "result":"2024"}]))
        self.assertEqual(len(llm.prompts), 1)

    def test_answer_schema_retry_not_block_verdict(self):
        llm = FakeLLM('{"verdict":"maybe"}', '{"verdict":"BLOCK","reason":"Missing date",'
                      '"reopen":["n1"],"new_needs":[]}')
        with self.assertLogs("critic", level="WARNING"):
            result = asyncio.run(check_answer(llm, "date?", self.state(), "2024"))
        self.assertEqual(result["verdict"], "BLOCK")
        self.assertEqual(len(llm.prompts), 2)

    def test_retry_budget_exhaustion(self):
        llm = FakeLLM("bad", "bad", "bad")
        with self.assertLogs("critic", level="WARNING"):
            with self.assertRaisesRegex(CriticOutputError, "initialize:.*3 attempts"):
                asyncio.run(initialize(llm, "date?", []))
        self.assertEqual(len(llm.prompts), 3)

    def test_review_retry_explains_report_and_source_ids_separately(self):
        wrong = {"updates":[{"need_id":"n1","report_id":"r1.1:o1:1",
                             "value":"2024","quote":"2024","verdict":"sufficient"}]}
        correct = {"updates":[{**wrong["updates"][0],"report_id":"r1.1",
                                "source_id":"r1.1:o1:1"}]}
        llm = FakeLLM(json.dumps(wrong), json.dumps(correct))
        with self.assertLogs("critic", level="WARNING"):
            result = asyncio.run(review(llm,"date?",self.state(),[{
                "id":"r1.1","observations":[{"id":"r1.1:o1:1","text":"2024","success":True}]}]))
        self.assertEqual(result, correct)
        self.assertIn("report_id='r1.1' AND source_id='r1.1:o1:1'", llm.prompts[1])


if __name__ == "__main__":
    unittest.main()
