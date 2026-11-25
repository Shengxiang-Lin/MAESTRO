"""CPU tests for the adaptive filter, intervention validation and projection."""
import asyncio
import json
import unittest

from supervision import trigger, validate, project, decide, allowed_actions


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
        rs = [report(i, result=str(i)) for i in range(1, 9)]
        self.assertEqual(trigger(rs, rs[-1:])["kind"], "inefficient")

    def test_loop_not_same_round(self):
        rs = [report(i) for i in range(1, 6)]
        self.assertEqual(trigger(rs, rs[-1:])["reason"], "repeated task and observation")
        for r in rs:
            r["attempt"] = 1
        self.assertIsNone(trigger(rs, rs))

    def test_long_and_projection(self):
        r = report(1, trace="Evidence: timestamp 2024. " + "noise "*600)
        e = trigger([r], [r])
        self.assertEqual(e["kind"], "excessive")
        d = {"action":"correct_observation","analysis":"long","params":{
            "report_id":"r1.1","spans":["Evidence: timestamp 2024."]}}
        validate(d, e, [r], True)
        p = project([r], {"r1.1":"Evidence: timestamp 2024."}, {})
        self.assertEqual(p[0]["supervisor_observation"], "Evidence: timestamp 2024.")
        self.assertNotIn("result", p[0])
        self.assertEqual(r["result"], "2024")
        self.assertNotIn("trace_summary", p[0])
        self.assertIn("noise", r["trace_summary"])
        d["params"]["spans"] = ["invented"]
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

    def test_inefficiency_action_space(self):
        self.assertEqual(allowed_actions({"kind":"inefficient"}, True),
                         ["approve", "provide_guidance"])


if __name__ == "__main__":
    unittest.main()
