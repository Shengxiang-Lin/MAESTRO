"""Mocked online integration tests (repository Python dependencies required)."""
import asyncio
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
for p in (HERE.parent.parent, HERE.parent, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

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
            mask_model_names=False)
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
            await agent._refresh()
            agent.task_entries.append({"attempt":1,"result":"April 2","status":"done"})
            await agent._refresh()
            self.assertTrue(agent._ledger.ready())
            await agent._refresh()
            self.assertEqual(len(fake.prompts), 2)
            agent.task_entries.append({"attempt":2,"result":"April 3","status":"done"})
            await agent._refresh()
            self.assertEqual([r["id"] for r in agent._latest], ["r2.1"])
            self.assertFalse(agent._ledger.ready())
        asyncio.run(run())

    def test_gate_blocks_and_replans(self):
        agent, fake = self.agent([{"action":"delegate_task","params":{"tasks":[]}}])
        agent._ledger.add_needs([{"id":"n1","description":"date"}])
        with patch.object(OmniDecisionMainAgent, "_build_prompt", return_value="ledger"):
            result, _ = asyncio.run(agent._before_execute(
                {"action":"complete","params":{"answer":"April 2"}}, "raw"))
        self.assertEqual(result["action"], "delegate_task")
        self.assertFalse(agent._gate["passed"])
        self.assertFalse(agent._gate["forced_answer"])

    def test_last_attempt_forced(self):
        agent, _ = self.agent([], attempt=3)
        result, _ = asyncio.run(agent._before_execute(
            {"action":"complete","params":{"answer":"April 2"}}, "raw"))
        self.assertEqual(result["action"], "complete")
        self.assertTrue(agent._gate["forced_answer"])


if __name__ == "__main__":
    unittest.main()
