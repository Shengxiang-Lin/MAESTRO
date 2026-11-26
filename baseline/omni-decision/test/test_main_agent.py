"""Mocked online integration tests (repository Python dependencies required)."""
import asyncio
import json
import unittest
from unittest.mock import patch

from main_agent import OmniDecisionMainAgent


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []

    async def __call__(self, prompt, **kwargs):
        self.prompts.append(prompt)
        return json.dumps(self.responses.pop(0))


class PlannerTests(unittest.TestCase):
    def agent(self, responses, attempt=1, max_attempts=3):
        # construct avoids a real model backend or tool invocation.
        fake = FakeLLM(responses)
        agent = OmniDecisionMainAgent.model_construct(
            llm=fake, instruction="Find date", attempt=attempt,
            max_attempts=max_attempts, meta={}, task_entries=[],
            mask_model_names=False, sub_models=["worker"], masked_sub_models=["worker"])
        return agent, fake

    def test_incremental_review(self):
        agent, fake = self.agent([
            {"needs":[{"id":"n1","description":"date"}]},
            {"updates":[{"need_id":"n1","report_id":"r1.1",
                         "value":"April 2","quote":"April 2","verdict":"sufficient"}]},
            {"updates":[{"need_id":"n1","report_id":"r2.1",
                         "value":"April 3","quote":"April 3","verdict":"conflicting"}]},
        ])
        async def run():
            await agent._refresh_ledger()
            agent.task_entries.append({"attempt":1,"result":"April 2","status":"done"})
            await agent._refresh_ledger()
            self.assertTrue(agent._ledger.ready())
            await agent._refresh_ledger()
            self.assertEqual(len(fake.prompts), 2)
            agent.task_entries.append({"attempt":2,"result":"April 3","status":"done"})
            await agent._refresh_ledger()
            self.assertEqual([r["id"] for r in agent._latest], ["r2.1"])
            self.assertFalse(agent._ledger.ready())
        asyncio.run(run())

    def test_gate_blocks_and_replans(self):
        agent, fake = self.agent([{"action":"delegate_task","params":{"tasks":[
            {"task_instruction":"Find the missing date", "context":"Need n1"}]}}])
        agent._ledger.add_needs([{"id":"n1","description":"date"}])
        with patch.object(OmniDecisionMainAgent, "_build_prompt", return_value="ledger"):
            result, _ = asyncio.run(agent._before_execute(
                {"action":"complete","params":{"answer":"April 2"}}, "raw"))
        self.assertEqual(result["action"], "delegate_task")
        self.assertFalse(agent._gate["passed"])
        self.assertFalse(agent._gate["forced_answer"])

    def test_replan_rejects_repeated_complete_then_delegates(self):
        agent, fake = self.agent([
            {"action":"complete","params":{"answer":"guess"}},
            {"action":"delegate_task","params":{"tasks":[{"task_instruction":"Find date"}]}}
        ])
        agent._ledger.add_needs([{"id":"n1","description":"date"}])
        with patch.object(OmniDecisionMainAgent, "_build_prompt", return_value="ledger"):
            with self.assertLogs("critic", level="WARNING"):
                action, _ = asyncio.run(agent._before_execute(
                    {"action":"complete","params":{"answer":"guess"}}, "raw"))
        self.assertEqual(action["action"], "delegate_task")
        self.assertIn("n1", agent._feedback)
        self.assertEqual(len(fake.prompts), 2)

    def test_revision_exhaustion_dispatches_gap_instead_of_forcing_answer(self):
        complete = {"action":"complete","params":{"answer":"guess"}}
        agent, fake = self.agent([complete] * 3)
        agent._ledger.add_needs([{"id":"n1","description":"date"}])
        with patch.object(OmniDecisionMainAgent, "_build_prompt", return_value="ledger"):
            with self.assertLogs("critic", level="WARNING"):
                action, _ = asyncio.run(agent._before_execute(complete, "raw"))
        self.assertEqual(action["action"], "delegate_task")
        self.assertFalse(agent._gate["forced_answer"])
        self.assertFalse(agent._gate["passed"])
        self.assertTrue(agent._gate["replan_failed"])
        self.assertTrue(agent._gate["repair_delegation"])
        self.assertEqual(agent._gate["repair_target"], "n1")
        self.assertEqual(action["params"]["tasks"][0]["model"], "worker")
        self.assertIn("date", action["params"]["tasks"][0]["task_instruction"])

    def test_blank_answer_and_failed_replan_do_not_end_early(self):
        complete = {"action":"complete","params":{"answer":"   "}}
        agent, fake = self.agent([complete] * 3)
        with patch.object(OmniDecisionMainAgent, "_build_prompt", return_value="ledger"):
            with self.assertLogs("critic", level="WARNING"):
                action, _ = asyncio.run(agent._before_execute(complete, "raw"))
        self.assertEqual(action["action"], "delegate_task")
        self.assertFalse(agent._gate["forced_answer"])
        self.assertTrue(agent._gate["repair_delegation"])

    def closed_agent(self, responses):
        agent, fake = self.agent(responses)
        agent._ledger.add_needs([{"id":"n1","description":"date"}])
        agent._ledger.apply({"updates":[{"need_id":"n1","report_id":"r1",
            "value":"April 2","quote":"April 2","verdict":"sufficient"}]},
            [{"id":"r1","result":"April 2"}])
        return agent, fake

    def test_answer_only_block_allows_revision_and_checks_again(self):
        block = {"requirement_coverage":True,"evidence_support":True,
                 "computation_consistency":False,"reason":"Incorrect arithmetic",
                 "reopen":[],"new_needs":[]}
        passed = {"requirement_coverage":True,"evidence_support":True,
                  "computation_consistency":True,"reason":"Answer supported",
                  "reopen":[],"new_needs":[]}
        agent, fake = self.closed_agent([block,
            {"action":"complete","params":{"answer":"April 2"}}, passed])
        action, _ = asyncio.run(agent._before_execute(
            {"action":"complete","params":{"answer":"April 3"}}, "raw"))
        self.assertEqual(action["params"]["answer"], "April 2")
        self.assertTrue(agent._gate["passed"])
        self.assertFalse(agent._gate["forced_answer"])
        self.assertEqual(len(fake.prompts), 3)
        self.assertIn("Revise the answer", fake.prompts[1])

    def test_revised_answer_still_blocked_dispatches_within_budget(self):
        block = {"requirement_coverage":False,"evidence_support":True,
                 "computation_consistency":True,"reason":"Wrong requested field",
                 "reopen":[],"new_needs":[]}
        agent, _ = self.closed_agent([block,
            {"action":"complete","params":{"answer":"April 4"}}, block])
        action, _ = asyncio.run(agent._before_execute(
            {"action":"complete","params":{"answer":"April 3"}}, "raw"))
        self.assertEqual(action["action"], "delegate_task")
        self.assertTrue(agent._gate["repair_delegation"])
        self.assertFalse(agent._gate["passed"])
        self.assertFalse(agent._gate["forced_answer"])

    def test_repair_targets_runnable_prerequisite_not_blocked_child(self):
        agent, _ = self.agent([])
        agent._ledger.add_needs([{"id":"n1","description":"entity"},
            {"id":"n2","description":"date","depends_on":["n1"]}])
        action, _ = agent._gap_delegation()
        self.assertEqual(agent._gate["repair_target"], "n1")
        self.assertIn("entity", action["params"]["tasks"][0]["task_instruction"])

    def test_pending_rechecked_without_reading_old_report_as_new(self):
        agent, fake = self.agent([
            {"needs":[{"id":"n1","description":"entity"},
                      {"id":"n2","description":"year","depends_on":["n1"]}]},
            {"updates":[{"need_id":"n2","report_id":"r1.1","value":"1994",
                         "quote":"1994","verdict":"sufficient"}]},
            {"updates":[{"need_id":"n1","report_id":"r2.1","value":"A",
                         "quote":"A","verdict":"sufficient"}]},
            {"rechecks":[{"evidence_id":"e1","verdict":"sufficient",
                          "reason":"Quote refers to the now-confirmed entity A"}]},
        ])
        async def run():
            await agent._refresh_ledger()
            agent.task_entries.append({"attempt":1,"result":"A was published in 1994"})
            await agent._refresh_ledger()
            self.assertFalse(agent._ledger.ready())
            agent.task_entries.append({"attempt":2,"result":"A"})
            await agent._refresh_ledger()
            self.assertTrue(agent._ledger.ready())
            self.assertEqual([r["id"] for r in agent._latest], ["r2.1"])
            await agent._refresh_ledger()
            self.assertEqual(len(fake.prompts), 4)
        asyncio.run(run())

    def test_completion_does_not_send_unusable_evidence_to_finalizer(self):
        agent, fake = self.agent([])
        agent._ledger.add_needs([{"id":"n1","description":"answer","blocking":False}])
        passed, reason = asyncio.run(agent._check_completion(
            {"action":"complete","params":{"answer":"guess"}}))
        self.assertFalse(passed)
        self.assertIn("n1", reason)
        self.assertEqual(fake.prompts, [])

    def test_two_steps_use_real_o1_prompt_and_delivered_raw_source(self):
        from orchestra.prompts.omnigaia import OmniGAIAMainAgentPrompt

        sub = {"task_instruction":"Find width","model":"qwen3.7-flash",
               "finish_result":{"result":"WRONG_REPORT_CLAIM","status":"done"},
               "trace_summary":"WRONG_SUMMARY_CLAIM", "trace":[
                   {"observation":{"message":"ready"}, "action":{
                       "action":"GoogleSearchAction","params":{"query":"width"}}},
                   {"observation":{"action":"GoogleSearchAction","success":True,
                                   "output":"Width: 68 mm"},
                    "action":{"action":"finish","params":{"result":"wrong"}}}]}

        class FakeTool:
            def __init__(self, name):
                self.name = name

            async def __call__(self, **params):
                return {"subtask_results":[sub]} if self.name == "delegate_task" else params

        agent, fake = self.agent([
            {"needs":[{"id":"n1","description":"width"}]},
            {"action":"delegate_task","params":{"tasks":[{"task_instruction":"Find width"}]}},
            {"updates":[{"need_id":"n1","report_id":"r1.1","source_id":"r1.1:o1:1",
                         "value":"68 mm","quote":"68 mm","verdict":"sufficient"}]},
            {"action":"complete","params":{"answer":"68"}},
            {"requirement_coverage":True,"evidence_support":True,
             "computation_consistency":True,"reason":"Width is supported","new_needs":[],"reopen":[]},
        ], attempt=0)
        agent.prompt_builder = OmniGAIAMainAgentPrompt
        agent.tools = [FakeTool("delegate_task"), FakeTool("complete")]

        async def run():
            first, _ = await agent.step(None, [])
            self.assertEqual(first["action"], "delegate_task")
            second, _ = await agent.step(None, [])
            self.assertEqual(second["action"], "complete")
            self.assertTrue(second["decision_record"]["finish_gate"]["passed"])
            self.assertEqual(agent._ledger.facts["n1"]["value"], "68 mm")
            self.assertEqual(agent._ledger.evidence[0]["source"]["params"], {"query":"width"})
            # Only the transient critic sees report claims. Planner/finalizer see
            # reducer-approved support, never a parallel path around verification.
            self.assertIn("Width: 68 mm", fake.prompts[2])
            self.assertNotIn("WRONG_SUMMARY_CLAIM", fake.prompts[2])
            self.assertNotIn("WRONG_REPORT_CLAIM", fake.prompts[3])
            self.assertNotIn("WRONG_REPORT_CLAIM", fake.prompts[4])
        asyncio.run(run())

    def test_final_delegation_is_revised_to_completion(self):
        agent, fake = self.agent([{"action":"complete","params":{"answer":"best supported"}}],
                                 attempt=3)
        agent._ledger.add_needs([{"id":"n1","description":"date"}])
        action, _ = asyncio.run(agent._before_execute(
            {"action":"delegate_task","params":{"tasks":[{"task_instruction":"retry"}]}}, "raw"))
        self.assertEqual(action["action"], "complete")
        self.assertTrue(agent._gate["forced_answer"])
        self.assertFalse(agent._gate["passed"])
        self.assertEqual(len(fake.prompts), 1)

    def test_last_attempt_forced(self):
        agent, _ = self.agent([], attempt=3)
        result, _ = asyncio.run(agent._before_execute(
            {"action":"complete","params":{"answer":"April 2"}}, "raw"))
        self.assertEqual(result["action"], "complete")
        self.assertTrue(agent._gate["forced_answer"])


if __name__ == "__main__":
    unittest.main()
