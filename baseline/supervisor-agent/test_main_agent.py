"""Integration tests for the O1 feedback boundary; no live model or tool calls."""
import asyncio
import json
import unittest

from main_agent import SupervisorMainAgent


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []

    async def __call__(self, prompt, **kwargs):
        self.prompts.append(prompt)
        response = self.responses.pop(0)
        return response if isinstance(response, str) else json.dumps(response)


class PromptBuilder:
    @staticmethod
    def build_prompt(**kwargs):
        return json.dumps(kwargs, ensure_ascii=False)


def worker(steps=4, status="done", summary="Candidate year.", trace=None):
    return {"task_instruction":"Find year", "model":"worker",
            "steps_taken":steps, "statistics":{"max_steps":30},
            "finish_result":{"status":status,"result":"1998","summary":summary},
            "trace_summary":"Routine search.\nAudio failed; year inferred.\nRedundant navigation.",
            "trace":trace or []}


def approval():
    return {"action":"approve","analysis":"Continue","params":{}}


class SupervisorMainTests(unittest.TestCase):
    def agent(self, responses):
        return SupervisorMainAgent.model_construct(
            llm=FakeLLM(responses), instruction="Find year", meta={},
            task_entries=[], history=[], context="", sub_models=["worker"],
            masked_sub_models=["worker"], max_attempts=10, attempt=1,
            prompt_builder=PromptBuilder(), mask_model_names=False)

    def test_trigger_uses_counts_without_exposing_raw_steps(self):
        a = self.agent([{"action":"provide_guidance","analysis":"Loop",
                         "params":{"guidance":"Switch retrieval strategy."}}])
        secret = "RAW_PRIVATE_STEP_CONTENT"
        trace = [{"action":{"action":"Search","params":{"q":secret}},
                  "observation":{"action":"Search","success":True,"output":secret},
                  "raw_response":secret,"info":{}} for _ in range(5)]
        a._update_context("delegate_task", {}, {
            "subtask_results":[worker(5,trace=trace)], "total_cost":0.0})
        asyncio.run(a._refresh())
        self.assertEqual(a._current["trigger"]["kind"],"inefficient")
        self.assertEqual(a._execution_stats["r1.1"]["max_repeated_action"],5)
        prompt = a.llm.prompts[0]
        self.assertIn("repeated worker actions",prompt)
        self.assertNotIn(secret,prompt)
        self.assertNotIn("max_repeated_action",prompt)
        main_prompt = a._build_prompt(context=a.context,
            subtask_history=a._format_subtask_history(),attempt_index=2)
        self.assertIn("Switch retrieval strategy.",main_prompt)
        self.assertNotIn(secret,main_prompt)
        self.assertNotIn("max_repeated_action",main_prompt)
        asyncio.run(a._refresh())
        self.assertIsNone(a._current["trigger"])
        self.assertEqual(len(a.llm.prompts),1)

    def test_verification_uses_existing_worker_without_tool_inheritance(self):
        a = self.agent([{"action":"run_verification","analysis":"Incomplete",
                         "params":{"report_id":"r1.1","task":"Check the date independently."}}])
        a._origin["r1.1"] = {"model":"worker","tools":["ParseAudioAction"]}
        a._update_context("delegate_task",{},worker(4,"partial"))
        asyncio.run(a._refresh())
        a.attempt = 2
        decision,_ = asyncio.run(a._before_execute(
            {"action":"complete","params":{"answer":"1998"}},"raw"))
        task = decision["params"]["tasks"][0]
        self.assertNotIn("tools",task)
        self.assertEqual(task["context"],"")
        self.assertEqual(task["model"],"worker")
        self.assertIn("Focus only on this check",task["task_instruction"])
        self.assertEqual(a._pending["r2.1"],"r1.1")
        self.assertEqual(a._verification_rounds,1)
        # A failed, long verification result does not recursively trigger.
        a._update_context("delegate_task",{},worker(25,"partial"))
        asyncio.run(a._refresh())
        self.assertIsNone(a._current["trigger"])
        self.assertEqual(a._links["r2.1"],"r1.1")
        self.assertIn("verification_of",a._format_subtask_history())
        # Verification steps do not advance the ordinary-work clock.
        a.attempt = 3
        a._update_context("delegate_task",{},worker(3))
        asyncio.run(a._refresh())
        self.assertIsNone(a._current["trigger"])
        self.assertEqual(len(a.llm.prompts),1)

    def test_correct_observation_preserves_report_and_original_history(self):
        a = self.agent([{"action":"correct_observation","analysis":"Verbose",
                         "params":{"report_id":"r1.1","keep_lines":["2"]}}])
        a._update_context("delegate_task",{},worker(2,"partial"))
        asyncio.run(a._refresh())
        self.assertEqual(a._current["decision"]["action"],"correct_observation")
        visible = json.loads(a._format_subtask_history())[0]
        self.assertEqual(visible["result"],"1998")
        self.assertEqual(visible["summary"],"Candidate year.")
        self.assertEqual(visible["trace_summary"],"Audio failed; year inferred.")
        self.assertIn("Redundant navigation.",a.task_entries[0]["trace_summary"])
        self.assertTrue(visible["trace_summary_purified"])

    def test_exhausted_supervision_is_logged_and_not_dispatched(self):
        a = self.agent(["bad"]*3)
        a._update_context("delegate_task",{},worker(2,"partial"))
        asyncio.run(a._refresh())
        self.assertEqual(a._current["decision"]["diagnostic"]["attempts"],3)
        self.assertEqual(a._verify,{})
        self.assertEqual(a._corrections,{})
        self.assertEqual(a._guidance,"")
        self.assertEqual(len(a.llm.prompts),3)
        self.assertIn("1998",a._format_subtask_history())

    def test_final_attempt_cannot_schedule_verification(self):
        a = self.agent([approval()])
        a.attempt = 9
        a._update_context("delegate_task",{},worker(2,"partial"))
        asyncio.run(a._refresh())
        payload = json.loads(a.llm.prompts[0][a.llm.prompts[0].index('{"global_task"'):])
        self.assertNotIn("run_verification",payload["allowed_actions"])
        self.assertEqual(a._verify,{})


if __name__ == "__main__":
    unittest.main()
