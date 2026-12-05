"""Field-level routing diagnostics do not replace executable Macro contracts."""
import unittest
from types import SimpleNamespace

from environment.task_construction.execution.field_scope import field_scope, repair_scope
from environment.supervision.task_progress import task_progress


def fixture():
    scene = {
        "problem_spec": {"macro_plan": {"source_schemas": {
            "ledger": {"event_year": "int", "event_id": "str"},
            "directory": {"entity_0": "str"},
        }}},
        "macro_graph": {"tasks": [
            {"task_id": "a", "source_ids": ["ledger", "directory"],
             "depends_on": [], "outputs": {"typed_relation": ["event_id", "entity_0"]},
             "required_tools": ["GoogleSearchAction", "ExtractUrlContentAction"],
             "operator_chain": [
                 {"op": "scan", "source_id": "ledger",
                  "evidence_acquisition": {"tool_steps": [{"tool": "GoogleSearchAction"}]}},
                 {"op": "lookup_by_key", "source_id": "directory",
                  "evidence_acquisition": {"tool_steps": [{"tool": "ExtractUrlContentAction"}]}},
             ]},
            {"task_id": "b", "source_ids": [], "depends_on": ["a"],
             "outputs": {"typed_relation": ["answer"]}, "operator_chain": []},
        ]},
    }
    tasks = {t["task_id"]: t for t in scene["macro_graph"]["tasks"]}
    return scene, tasks


class FieldScopeTests(unittest.TestCase):
    def test_input_only_dispute_keeps_full_contract(self):
        scene, tasks = fixture()
        scope = field_scope(scene, tasks["a"], "event_year")
        self.assertEqual(scope["resolution"], "single_source_candidate")
        self.assertEqual(scope["direct_acquisition_candidates"][0]["source_id"], "ledger")
        self.assertEqual(scope["direct_acquisition_candidates"][0]["tools"], ["GoogleSearchAction"])
        self.assertEqual(scope["macro_required_tools"], tasks["a"]["required_tools"])
        state = SimpleNamespace(scene=scene, tasks=tasks,
                                required_parent_fields=lambda child, parent: {"event_id"},
                                decision_dependents=lambda tid: {"b"})
        repair = repair_scope(state, "a", ["entity_0"], {"attribute": "event_year"})
        self.assertEqual(repair["direct_consumers"],
                         [{"task_id": "b", "potentially_affected_fields": ["event_id"]}])
        self.assertEqual(field_scope(scene, tasks["a"], "midpoint_date")["resolution"],
                         "no_direct_source_candidate")

    def test_grouped_fields_are_not_overwritten(self):
        scene, tasks = fixture()
        requests = [
            {"execution_binding": {"macro_task_id": "a"},
             "target_fields": [field], "operation": "complete_partial_evidence",
             "main_visible_justification": "Missing " + field}
            for field in ("event_id", "entity_0")
        ]
        progress = task_progress(scene, {}, ["a"], requests=requests)
        item = progress["current_investigations"][0]
        self.assertEqual(item["current_focus_fields"], ["event_id", "entity_0"])
        self.assertEqual(item["observed_needs"], ["Missing event_id", "Missing entity_0"])
