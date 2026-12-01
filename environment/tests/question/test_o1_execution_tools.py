"""Offline checks for the exact O1 tool contract."""
from copy import deepcopy
import unittest

from environment.task_construction.execution.evidence_tools import (
    EXECUTION_TOOL_CONTRACT_VERSION, bind_source_tools,
    registered_o1_tool_names, computation_for_operator,
    tools_from_primitive_steps, validate_scene_evidence_tools,
)
from environment.tests.question_fixtures import current_scene
from environment.trajectory_synthesis.main.action_author import _assignment
from environment.trajectory_synthesis.main.prompt_renderer import source_catalog, o1_initial_instruction
from environment.trajectory_synthesis.subagent.realize import realize_scene

class O1ExecutionToolTests(unittest.TestCase):
    def test_exact_registry_and_computation(self):
        self.assertEqual(set(registered_o1_tool_names()), {
            "GoogleSearchAction", "ExtractUrlContentAction", "ExecuteCodeAction",
            "ImageAnalysisAction", "ParseAudioAction", "VideoAnalysisAction",
        })
        step = {"id": "compute", "op": "goal_compute",
                "goal_operation": {"op": "geographic_distance"}}
        step["computation_execution"] = computation_for_operator(step)
        self.assertEqual(tools_from_primitive_steps([step]), ["ExecuteCodeAction"])
        self.assertIsNone(computation_for_operator({
            "op": "goal_compute", "goal_operation": {"op": "compare_select"}}))

    def test_source_routes_and_url_visibility(self):
        base = {"source_id": "web", "modality": "text", "title": "Records",
                "purpose": "Find facts", "access_mode": "browse"}
        routes = {}
        for ordinal in range(40):
            bound = bind_source_tools(base, seed=17, ordinal=ordinal,
                                      record_id=str(ordinal))
            routes[bound["acquisition_route"]] = bound
        self.assertEqual(set(routes), {"search_only", "direct_extract", "search_then_extract"})
        self.assertIn("resource_url", routes["direct_extract"])
        self.assertNotIn("resource_url", routes["search_then_extract"])
        self.assertNotIn("simulated_page_url", routes["search_only"])
        media = bind_source_tools({
            **base, "modality": "audio", "access_mode": "keyed_lookup",
            "key_field": "case_id"}, seed=17, ordinal=0, record_id="0")
        self.assertEqual(media["evidence_access"]["tool"], "ParseAudioAction")

    def test_scene_to_report_and_assignment(self):
        scene = current_scene(0)
        self.assertEqual(scene["problem_spec"]["evidence_tool_contract_version"],
                         EXECUTION_TOOL_CONTRACT_VERSION)
        self.assertEqual(validate_scene_evidence_tools(scene), [])
        catalog = source_catalog(scene)
        prompt = o1_initial_instruction(scene)
        for source in scene["problem_spec"]["sources"]:
            route = source["acquisition_route"]
            if route == "direct_extract":
                self.assertIn(source["resource_url"], prompt)
            elif route == "search_then_extract":
                self.assertNotIn(source["simulated_page_url"], prompt)
        reports = {r["macro_task_id"]: r for r in realize_scene(scene)["macro_tasks"]}
        for task in scene["macro_graph"]["tasks"]:
            self.assertEqual(task["required_tools"],
                             tools_from_primitive_steps(task["operator_chain"]))
            self.assertEqual(task["required_tools"], reports[task["task_id"]]["required_tools"])
            if not task["depends_on"]:
                assignment = _assignment(task, catalog, {})
                self.assertEqual(assignment["tools"], task["required_tools"])
        broken = deepcopy(scene)
        broken["macro_graph"]["tasks"][0]["required_tools"] = ["NotAnO1Tool"]
        self.assertTrue(validate_scene_evidence_tools(broken))
