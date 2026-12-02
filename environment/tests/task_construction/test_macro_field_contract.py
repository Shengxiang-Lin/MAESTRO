"""Field necessity is scoped to actual source columns and operator lineage."""
import unittest
from copy import deepcopy

from environment.task_construction.execution.field_contract import macro_field_contract, contextual_field_role
from environment.typed_evidence import materialize_values


def fixture():
    def task(tid,source,steps,output,parents=(),external=(),inputs=None):
        return {"task_id":tid,"source_ids":[source] if source else [],"operator_chain":steps,
                "program_node_id":steps[-1]["id"],"outputs":{"typed_relation":output},
                "depends_on":list(parents),"external_inputs":list(external),"input_schema":inputs or {}}
    def node(n,op,inputs=(),**kwargs):
        return {"id":n,"op":op,"inputs":list(inputs),**kwargs}
    a=task("a","events_a",[node("s1","scan",source_id="events_a"),
        node("f1","filter_gte",["s1"],field="event_year",value=2025),
        node("p1","project",["f1"],fields=["event_id"])],["event_id"])
    b=task("b","events_b",[node("s2","scan",source_id="events_b"),
        node("p2","project",["s2"],fields=["event_id"],rename_fields={"event_id":"other_id"})],["other_id"])
    end=task("end",None,[node("j","join",["p1","p2"],left_on="event_id",right_on="other_id")],
             ["event_id","other_id"],["a","b"],["p1","p2"],
             {"input_0":["event_id"],"input_1":["other_id"]})
    cols=["event_id","event_year","event_name"]
    schemas={"events_a":{f:"str" for f in cols},"events_b":{f:"str" for f in cols}}
    scene={"question":"Find the relevant organizer.","macro_graph":{"tasks":[a,b,end],"terminal_task_id":"end"},
           "problem_spec":{"macro_plan":{"source_schemas":schemas}},
           "gold_trace":[{"node_id":n,"schema":s} for n,s in
              [("s1",cols),("f1",cols),("p1",["event_id"]),("s2",cols),("p2",["other_id"]),("j",["event_id","other_id"])]],
           "world":{"sources":{sid:{"schema":cols,"observations":[{"values":{"event_id":subject,"event_year":2025,"event_name":"Meeting"}}]}
                                for sid,subject in [("events_a","A"),("events_b","B")]}}}
    return scene


class MacroFieldContractTests(unittest.TestCase):
    def test_filter_and_renamed_output_have_different_local_roles(self):
        scene=fixture()
        a=macro_field_contract(scene,"a")["sources"]["events_a"]
        b=macro_field_contract(scene,"b")["sources"]["events_b"]
        self.assertEqual(a["constraint_required_fields"],["event_year"])
        self.assertEqual(a["decision_required_fields"],["event_id","event_year"])
        self.assertEqual(b["handoff_required_fields"],["event_id"])
        self.assertIn("event_year",b["optional_fields"])
        self.assertIn("event_name",a["optional_fields"])
        self.assertEqual(macro_field_contract(scene,"b")["output_lineage"]["other_id"],[["source","events_b","event_id"]])

    def test_native_report_conflict_uses_scoped_output_contract(self):
        from types import SimpleNamespace
        from environment.evidence_intervention.inspection.goal_assessment import unused_display_field
        from environment.evidence_intervention.state_machine import ExecutionState
        from environment.evidence_intervention.reporting.surface import render_records
        scene = fixture()
        tasks = {t["task_id"]: t for t in scene["macro_graph"]["tasks"]}
        # A native year is delivered by b but neither its own acquisition
        # nor its sole consumer depends on it.
        b = tasks["b"]
        b["operator_chain"][-1]["fields"].append("event_year")
        b["outputs"]["typed_relation"].append("event_year")
        next(n for n in scene["gold_trace"] if n["node_id"] == "p2")["schema"].append("event_year")
        end = tasks["end"]
        end["input_schema"]["input_1"].append("event_year")
        next(n for n in scene["gold_trace"] if n["node_id"] == "j")["schema"].append("event_year")
        end["operator_chain"].append({"id": "final", "op": "project", "inputs": ["j"],
                                      "fields": ["event_id", "other_id"]})
        end["program_node_id"] = "final"
        scene["gold_trace"].append({"node_id": "final", "schema": ["event_id", "other_id"]})
        # No renamed projection in the tested producer: the existing
        # conservative guard intentionally rejects those.
        b["operator_chain"][-1].pop("rename_fields")
        b["operator_chain"][-1]["fields"][0] = "event_id"
        b["outputs"]["typed_relation"][0] = "event_id"
        next(n for n in scene["gold_trace"] if n["node_id"] == "p2")["schema"][0] = "event_id"
        end["operator_chain"][0]["right_on"] = "event_id"
        end["input_schema"]["input_1"][0] = "event_id"
        next(n for n in scene["gold_trace"] if n["node_id"] == "j")["schema"] = ["event_id", "event_year"]
        end["operator_chain"][-1]["fields"] = ["event_id"]
        end["outputs"]["typed_relation"] = ["event_id"]
        scene["gold_trace"][-1]["schema"] = ["event_id"]
        state = SimpleNamespace(scene=scene, tasks=tasks,
                    current={"b": SimpleNamespace(status="done")},
                    public_reports={"b": {"finish_result": {"status": "done",
                         "result": render_records([{"values": {"event_id": "B", "event_year": 2025}}]),
                         "summary": ""}}})
        state.required_parent_fields = lambda task, tid: ExecutionState.required_parent_fields(task, tid)
        self.assertIsNotNone(unused_display_field(state, "b", "event_year", ["2025", "2024"]))
        scene["question"] = "Find the organizer for an event after 2024."
        self.assertIsNone(unused_display_field(state, "b", "event_year", ["2025", "2024"]))
        self.assertIsNone(unused_display_field(state, "b", "event_id", ["A", "B"]))

    def test_same_name_other_subject_is_optional_but_same_subject_vetoes(self):
        scene=fixture()
        tasks={t["task_id"]:t for t in scene["macro_graph"]["tasks"]}
        record={"profile":"timeline","subject_field":"event_id","subject":"B",
                "source_fact_ref":"events_b:F1","values":materialize_values("timeline",0,1,{"event_year":2025}),
                "reference_relations":[]}
        self.assertEqual(contextual_field_role(scene,tasks,"b",record,{"event_year"}),"optional")
        scene["world"]["sources"]["events_a"]["observations"][0]["values"]["event_id"]="B"
        self.assertEqual(contextual_field_role(scene,tasks,"b",record,{"event_year"}),"required")
        scene["world"]["sources"]["events_a"]["observations"][0]["values"]["event_id"]="A"
        scene["question"]="Find the organizer after 2024."
        self.assertEqual(contextual_field_role(scene,tasks,"b",record,{"event_year"}),"unknown")

    def test_unknown_schema_abstains(self):
        scene=fixture()
        scene["gold_trace"]=[]
        self.assertIsNone(macro_field_contract(scene,"a"))

    def test_sort_ties_and_unique_are_not_optional(self):
        scene=fixture()
        task=scene["macro_graph"]["tasks"][1]
        task["operator_chain"].insert(1,{"id":"sort","op":"sort","inputs":["s2"],"field":"event_id"})
        task["operator_chain"][-1]["inputs"]=["sort"]
        scene["gold_trace"].append({"node_id":"sort","schema":["event_id","event_year","event_name"]})
        self.assertEqual(macro_field_contract(scene,"b")["sources"]["events_b"]["optional_fields"],[])

    def test_real_frozen_scene_contracts(self):
        from environment.tests.task_fixtures import current_scene
        scene=current_scene(0)
        for t in scene["macro_graph"]["tasks"]:
            c=macro_field_contract(scene,t["task_id"])
            self.assertIsNotNone(c,t["task_id"])
            for s in c["sources"].values():
                self.assertEqual(set(s["schema_fields"]),set(s["decision_required_fields"])|set(s["optional_fields"]))
                self.assertFalse(set(s["decision_required_fields"])&set(s["optional_fields"]))


    def test_shared_join_columns_survive_downstream_projection(self):
        scene=fixture()
        tasks=scene["macro_graph"]["tasks"]
        # Both parent products include event_year, but the consumer's
        # output projects it away. Join still requires equality of that
        # shared column independently of its named join keys.
        for i,tid in enumerate(("p1","p2")):
            tasks[i]["operator_chain"][-1]["fields"].append("event_year")
            tasks[i]["outputs"]["typed_relation"].append("event_year")
            next(n for n in scene["gold_trace"] if n["node_id"]==tid)["schema"].append("event_year")
        end=tasks[-1]
        end["input_schema"]["input_0"].append("event_year")
        end["input_schema"]["input_1"].append("event_year")
        next(n for n in scene["gold_trace"] if n["node_id"]=="j")["schema"].append("event_year")
        end["operator_chain"].append({"id":"end_project","op":"project","inputs":["j"],"fields":["event_id","other_id"]})
        end["program_node_id"]="end_project"
        scene["gold_trace"].append({"node_id":"end_project","schema":["event_id","other_id"]})
        for tid in ("a","b"):
            contract=macro_field_contract(scene,tid)
            self.assertIn("event_year",contract["handoff_required_fields"])
            self.assertNotIn("event_year",contract["optional_output_fields"])


class SharedConsumerContractTests(unittest.TestCase):
    def test_execution_and_structural_consumers_share_parent_field_analysis(self):
        from environment.task_construction.execution.field_contract import (
            required_parent_fields, static_consumer_requirements,
        )
        from environment.evidence_intervention.state_machine import ExecutionState
        from environment.evidence_intervention.inspection.goal_assessment import (
            static_consumer_requirements as intervention_consumers,
        )
        self.assertIs(ExecutionState.required_parent_fields, required_parent_fields)
        self.assertIs(intervention_consumers, static_consumer_requirements)
        tasks = {
            "p": {"outputs": {"typed_relation": ["name", "description"]}, "depends_on": []},
            "c": {"depends_on": ["p"], "external_inputs": ["p_out"],
                  "input_schema": {"input_0": ["name", "description"]},
                  "outputs": {"typed_relation": ["name"]}, "program_node_id": "out",
                  "operator_chain": [{"id": "out", "op": "project",
                                      "inputs": ["p_out"], "fields": ["name"]}]},
        }
        self.assertEqual(static_consumer_requirements(tasks, "p"),
                         [{"task_id": "c", "required_fields": ["name"]}])
        self.assertEqual(static_consumer_requirements(tasks, "p", step_guard=lambda step: False),
                         [{"task_id": "c", "required_fields": ["description", "name"]}])
