"""CPU tests for the adaptive filter, intervention validation and projection."""
import asyncio
import json
import unittest

from supervision import trigger, validate, project, decide, allowed_actions, purify
from execution_stats import execution_stats, batch_stats


def report(i, status="done", result="2024", task="Find year", trace=""):
    return {"id": f"r{i}.1", "attempt": i, "status": status, "task": task,
            "result": result, "summary": "", "trace_summary": trace}


class SupervisorTests(unittest.TestCase):
    def test_no_trigger(self):
        r = report(1)
        self.assertIsNone(trigger([r], [r]))
        self.assertIsNone(trigger([r], []))

    def test_error_precedes_excessive(self):
        r = report(1, status="partial", trace="x"*4000)
        self.assertEqual(trigger([r], [r])["kind"], "error")
        r = report(1, result="Error: timeout")
        self.assertEqual(trigger([r], [r])["kind"], "error")

    def test_periodic(self):
        rs = [report(i, result=str(i)) for i in range(1, 3)]
        stats = {"r1.1":{"steps_taken":7}, "r2.1":{"steps_taken":5}}
        self.assertIsNone(trigger(rs[:1], rs[:1], stats=stats))
        self.assertEqual(trigger(rs, rs[-1:], stats=stats)["kind"], "inefficient")
        rs.append(report(3))
        stats["r3.1"] = {"steps_taken":2}
        self.assertIsNone(trigger(rs, rs[-1:], stats=stats))
        self.assertIsNone(trigger(rs, [], stats=stats))

    def test_loop_not_same_round(self):
        rs = [report(i) for i in range(1, 6)]
        self.assertEqual(trigger(rs, rs[-1:])["reason"], "repeated task and observation")
        for r in rs:
            r["attempt"] = 1
        self.assertIsNone(trigger(rs, rs))

    def test_long_and_projection(self):
        r = report(1, trace="Evidence: timestamp 2024.\n" + "noise "*600)
        e = trigger([r], [r])
        self.assertEqual(e["kind"], "excessive")
        d = {"action":"correct_observation","analysis":"long","params":{
            "report_id":"r1.1","keep_lines":["1"]}}
        validate(d, e, [r], True)
        p = project([r], {"r1.1":"Evidence: timestamp 2024."}, {})
        self.assertEqual(p[0]["trace_summary"], "Evidence: timestamp 2024.")
        self.assertTrue(p[0]["trace_summary_purified"])
        self.assertEqual(p[0]["result"], "2024")
        self.assertEqual(p[0]["summary"], r["summary"])
        self.assertIn("noise", r["trace_summary"])
        d["params"]["keep_lines"] = ["999"]
        with self.assertRaises(ValueError):
            validate(d, e, [r], True)

    def test_budget_and_target(self):
        r = report(1, status="partial")
        e = trigger([r], [r])
        d = {"action":"run_verification","analysis":"missing",
             "params":{"report_id":"r1.1","task":"Inspect source"}}
        validate(d, e, [r], True)
        with self.assertRaises(ValueError):
            validate(d, e, [r], False)
        d["params"]["report_id"] = "r99.1"
        with self.assertRaises(ValueError):
            validate(d, e, [r], True)

    def test_verification_link(self):
        rs = [report(1), report(2)]
        p = project(rs, {}, {"r2.1":"r1.1"})
        self.assertEqual(p[1]["verification_of"], "r1.1")
        self.assertNotIn("verification_of", rs[1])

    def test_retry_and_decision(self):
        r = report(1, status="partial")
        outputs = iter(["bad", json.dumps({"action":"provide_guidance",
            "analysis":"missing","params":{"guidance":"Try alternate source."}})])
        async def llm(prompt):
            return next(outputs)
        decision = asyncio.run(decide(llm, json.loads, question="What year?",
            reports=[r], latest=[r], event=trigger([r],[r]), can_verify=True,
            dispatch_context={}, prior_events=[]))
        self.assertEqual(decision["action"], "provide_guidance")

    def test_protected_lines_survive_purification(self):
        r = report(1, trace="Retrieved candidate.\nAudio failed; identity inferred.\nDate 1998.\nRepeated routine search.")
        r["summary"] = "Candidate, not independently verified."
        clean = purify(r, ["1"])
        self.assertIn("Audio failed; identity inferred.", clean)
        self.assertIn("Date 1998.", clean)
        self.assertNotIn("Repeated routine search.", clean)
        p = project([r], {"r1.1":clean}, {})[0]
        self.assertEqual(p["summary"], r["summary"])
        self.assertEqual(p["result"], r["result"])

    def test_stats_align_outcome_to_previous_action(self):
        tool = {"action":"Search","params":{"query":"private-content","n":2}}
        failure = {"action":"Search","success":False,"error":"timeout"}
        trace = [{"action":tool,"observation":{},"info":{}},
                 {"action":tool,"observation":failure,"info":{}},
                 {"action":tool,"observation":failure,"info":{}},
                 {"action":{"action":"finish"},"observation":failure,"info":{}}]
        st = execution_stats({"trace":trace,"steps_taken":4})
        self.assertEqual(st["failed_tool_calls"], 3)
        self.assertEqual(st["max_consecutive_failures"], 3)
        self.assertEqual(st["max_repeated_action"], 3)
        self.assertEqual(st["tool_calls"], 3)
        self.assertNotIn("private-content", json.dumps(st))
        r = report(1)
        e = trigger([r],[r],stats={"r1.1":st})
        self.assertEqual(e["kind"],"error")
        self.assertNotIn("private-content", json.dumps(e))

    def test_repeated_successful_action_only_flags_inefficiency(self):
        trace = [{"action":{"action":"Search","params":{"q":"x"}},
                  "observation":{"action":"Search","success":True},"info":{}}
                 for _ in range(5)]
        st = execution_stats({"trace":trace})
        self.assertEqual(st["failed_tool_calls"], 0)
        self.assertEqual(st["max_repeated_action"], 5)
        r = report(1)
        self.assertEqual(trigger([r],[r],stats={"r1.1":st})["kind"], "inefficient")

    def test_invalid_actions_and_missing_trace(self):
        st = execution_stats({"trace":[{"action":{"action":"Invalid"},
                                        "info":{"error":"unknown_action"}}]*3})
        self.assertEqual(st["invalid_actions"], 3)
        self.assertEqual(st["tool_calls"], 0)
        self.assertEqual(st["max_consecutive_failures"], 3)
        missing = execution_stats({"steps_taken":9})
        self.assertEqual(missing["steps_taken"], 9)
        self.assertFalse(missing["trace_available"])
        self.assertEqual(missing["failed_tool_calls"], 0)

    def test_parallel_batch_crosses_period_once(self):
        rs = [report(1), report(1)]
        rs[1]["id"] = "r1.2"
        stats = batch_stats({"subtask_results":[{"steps_taken":7},{"steps_taken":10}]},1)
        self.assertEqual(trigger(rs,rs,stats=stats)["report_ids"], ["r1.1","r1.2"])
        r = report(2)
        stats["r2.1"] = {"steps_taken":2}
        self.assertIsNone(trigger(rs+[r],[r],stats=stats))

    def test_format_exhaustion_passes_through_with_diagnostic(self):
        r = report(1,status="partial")
        prompts = []
        async def llm(prompt):
            prompts.append(prompt)
            return "bad"
        decision = asyncio.run(decide(llm,json.loads,question="Year?",
            reports=[r],latest=[r],event=trigger([r],[r]),can_verify=True,
            dispatch_context={},prior_events=[]))
        self.assertEqual(decision["action"],"approve")
        self.assertEqual(decision["diagnostic"]["attempts"],3)
        self.assertEqual(len(prompts),3)

    def test_inefficiency_action_space(self):
        self.assertEqual(allowed_actions({"kind":"inefficient"}, True),
                         ["approve", "provide_guidance"])


if __name__ == "__main__":
    unittest.main()
