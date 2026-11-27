"""Offline regressions for GBG wire protocol and O1 integration."""
import asyncio
import json
import unittest

from governance import atomize, screen, verify, numbered_sources
from lineage import LineageGraph
from main_agent import GBGMainAgent


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []

    async def __call__(self, prompt, **kwargs):
        self.prompts.append(prompt)
        raw = self.responses.pop(0)
        return raw if isinstance(raw, str) else json.dumps(raw)


def report(rid="r1.1", result="5", summary="Total revenue was $5 million.",
           trace="Search retrieved the revenue.", status="done"):
    return {"id":rid, "task":"Find total revenue", "status":status,
            "result":result, "summary":summary, "trace_summary":trace}


def atom(source="2", spans=("1",), **kwargs):
    return {"source_id":source, "span_ids":list(spans), "kind":"factuality",
            "important":True, "uncertain":False,
            "question":"What was the total revenue in dollars?", **kwargs}


class GovernanceTests(unittest.TestCase):
    def test_atomize_valid_item_survives_bad_source_and_span(self):
        diagnostics = []
        llm = FakeLLM([{"atoms":[atom(), atom("99"), atom("2", ("99",))]}])
        rs = [report()]
        atoms = asyncio.run(atomize(llm, "Revenue?", rs, diagnostics))
        self.assertEqual(len(atoms), 1)
        self.assertEqual(atoms[0]["quote"], "Total revenue was $5 million.")
        self.assertEqual(len(diagnostics), 2)
        self.assertEqual(len(llm.prompts), 1)
        graph = LineageGraph()
        graph.ingest(rs, atoms)
        self.assertEqual(graph.nodes["c1"]["state"], "yellow")

    def test_bare_number_recovers_same_report_units(self):
        llm = FakeLLM([{"atoms":[atom("1")]}])
        result = asyncio.run(atomize(llm, "Revenue?", [report()]))
        self.assertEqual(result[0]["quote"], "Total revenue was $5 million.")
        self.assertEqual(result[0]["provenance"]["field"], "summary")

    def test_decimal_number_not_split_or_substring_match(self):
        r = report(result="5", summary="Price was $250. Revenue was $2.5 million.")
        llm = FakeLLM([{"atoms":[atom("1")]}])
        result = asyncio.run(atomize(llm, "Revenue?", [r]))
        self.assertEqual(result[0]["quote"], "5")
        self.assertTrue(result[0]["uncertain"])
        sources, _ = numbered_sources([r])
        self.assertEqual(sources[1]["spans"]["2"], "Revenue was $2.5 million.")

    def test_malformed_atomize_exhaustion_does_not_crash_or_release_raw(self):
        diag = []
        rs = [report()]
        atoms = asyncio.run(atomize(FakeLLM(["bad"]*3), "Revenue?", rs, diag))
        self.assertEqual(atoms, [])
        self.assertEqual(diag[-1]["phase"], "atomize")
        graph = LineageGraph()
        graph.ingest(rs, atoms)
        self.assertEqual(graph.projection()[0]["atoms"], [])

    def test_verification_invalid_output_is_unresolved(self):
        diag = []
        llm = FakeLLM([{"verdict":"maybe"}]*3)
        result = asyncio.run(verify(llm, {"text":"Revenue was $5 million."},
                                    report(), diag))
        self.assertEqual(result, {"verdict":"unresolved","quote":""})
        self.assertEqual(len(llm.prompts), 3)
        self.assertEqual(diag[-1]["phase"], "verify")

    def test_refutation_releases_fresh_exact_evidence(self):
        r = report("r2.1", "2.5", "Total revenue was $2.5 million.")
        llm = FakeLLM([{"verdict":"refuted","source_id":"2","span_ids":["1"]}])
        g = LineageGraph()
        g.ingest([report()], [{"report_id":"r1.1","quote":"Total revenue was $5 million.",
                 "kind":"factuality","important":True,"question":"What was revenue?"}])
        result = asyncio.run(verify(llm, g.nodes["c1"], r))
        g.adjudicate("c1", r, result["verdict"], result["quote"], result["provenance"])
        self.assertEqual(g.nodes["c1"]["state"], "red")
        self.assertEqual(g.nodes["c2"]["text"], "Total revenue was $2.5 million.")
        self.assertTrue(g.confirmed("c2"))

    def test_invalid_relation_only_drops_invalid_reference(self):
        r = report()
        g = LineageGraph()
        ids = g.ingest([r], [
            {"report_id":r["id"],"quote":q,"kind":"factuality",
             "important":True,"question":"What was revenue?"}
            for q in ("5","Total revenue was $5 million.")])
        diag = []
        llm = FakeLLM([{"decisions":[
            {"id":"c2","supports":["c1","future"],"contradicts":[],"depends_on":[]},
            {"id":"c1","supports":[],"contradicts":[],"depends_on":["c2"]}]}])
        decisions = asyncio.run(screen(llm,g,ids,diag))
        g.screen(ids, decisions)
        self.assertEqual(g.nodes["c2"]["supports"], ["c1"])
        self.assertEqual(g.nodes["c1"]["depends_on"], [])
        self.assertFalse(g.confirmed("c2"))
        self.assertEqual(len(diag), 2)

    def test_missing_screen_decision_remains_unverified(self):
        r = report()
        g = LineageGraph()
        ids = g.ingest([r], [{"report_id":r["id"],"quote":"5",
             "kind":"factuality","important":True,"question":"What was revenue?"}])
        decisions = asyncio.run(screen(FakeLLM([{"decisions":[]}]),g,ids,[]))
        g.screen(ids, decisions)
        self.assertFalse(g.confirmed("c1"))


class MainTests(unittest.TestCase):
    def agent(self, responses):
        return GBGMainAgent.model_construct(llm=FakeLLM(responses),
            instruction="Find revenue", sub_models=["worker"],
            masked_sub_models=["worker"], attempt=1, max_attempts=10,
            meta={}, task_entries=[], mask_model_names=False)

    def test_verification_not_restricted_to_original_tools(self):
        agent = self.agent([])
        r = report()
        agent._graph.ingest([r], [{"report_id":r["id"],"quote":"5",
            "kind":"factuality","important":True,"question":"What was revenue?"}])
        agent._origin["r1.1"] = {"model":"worker","tools":["VideoAnalysisAction"]}
        agent._selected = ["c1"]
        task = agent._verification_tasks()[0]
        self.assertNotIn("tools", task)
        self.assertEqual(task["context"], "")
        self.assertEqual(task["model"], "worker")

    def test_main_format_retry_preserves_raw_and_configured_worker(self):
        agent = self.agent(["invalid", {"action":"delegate_task","params":{"tasks":[
            {"task_instruction":"Find revenue"}]}}])
        decision, raw = asyncio.run(agent._generate_step_decision("Planner"))
        self.assertEqual(decision["params"]["tasks"][0]["model"], "worker")
        self.assertNotIn('"model"', raw)
        self.assertEqual(len(agent.llm.prompts), 2)

    def test_invalid_main_without_selected_verification_is_explicit_error(self):
        agent = self.agent(["bad"]*3)
        result, _ = asyncio.run(agent._generate_step_decision("Planner"))
        self.assertIsNone(result)
        self.assertEqual(agent._diagnostics[-1]["phase"], "main")

    def test_refresh_keeps_valid_atoms_and_handles_verify_failure(self):
        agent = self.agent([{"atoms":[atom("2"), atom("999")]},
            {"decisions":[{"id":"c1","supports":[],"contradicts":[],"depends_on":[]}]},
            {"verdict":"invalid"} , {"verdict":"invalid"}, {"verdict":"invalid"}])
        agent.task_entries.append({"attempt":1,"instruction":"Find revenue","status":"done",
                                   "result":"5","summary":"Total revenue was $5 million.",
                                   "trace_summary":"Search returned data"})
        asyncio.run(agent._refresh())
        self.assertEqual(len(agent._graph.nodes), 1)
        self.assertEqual(agent._seen, {"r1.1"})
        agent._pending["r2.1"] = "c1"
        agent.task_entries.append({"attempt":2,"instruction":"Verify revenue","status":"done",
                                   "result":"5","summary":"Total revenue was $5 million.",
                                   "trace_summary":"Search returned data"})
        asyncio.run(agent._refresh())
        self.assertEqual(agent._graph.verification_events[-1]["verdict"], "unresolved")
        self.assertFalse(agent._graph.confirmed("c1"))
        self.assertIn("r2.1", agent._seen)


if __name__ == "__main__":
    unittest.main()
