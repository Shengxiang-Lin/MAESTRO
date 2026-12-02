"""Regression coverage for closed public goal replay and fail-closed binding."""
import unittest
from copy import deepcopy

from environment.evidence_intervention.inspection.public_goal import parse_goal_rows, replay_public_goal


def fixture():
    op={"id":"compare","op":"compare_select","inputs":["a","b"],"output":"winner","type":"str","direction":"higher"}
    fmt={"id":"out","op":"goal_format","inputs":["compute"],"output_kind":"single_entity",
         "field_types":{"answer":"str"},"bindings":{"answer":"winner"},"output_field":"answer"}
    def parent(tid, fields):
        return {"task_id":tid,"program_node_id":tid,"outputs":{"typed_relation":fields}}
    a=parent("a",["entity_final","metric_a"])
    b=parent("b",["entity_final","metric_b"])
    t={"task_id":"t","program_node_id":"out","source_ids":[],"depends_on":["a","b"],
       "external_inputs":["a","b"],"input_schema":{"input_0":a["outputs"]["typed_relation"],"input_1":b["outputs"]["typed_relation"]},
       "operator_chain":[{"id":"join","op":"join","inputs":["a","b"],"left_on":"entity_final","right_on":"entity_final"},
                         {"id":"compute","op":"goal_compute","inputs":["join"],"goal_operation":op,
                          "input_fields":["metric_a","metric_b"],"output_field":"winner"},fmt],
       "outputs":{"typed_relation":["answer"]}}
    scene={"macro_graph":{"terminal_task_id":"t","tasks":[a,b,t]},
           "problem_spec":{"macro_plan":{"goal_spec":{"operations":[op],
              "output_spec":{"kind":"single_entity","fields":{"answer":"str"},"bindings":{"answer":"winner"}}}}},
           "gold_answer":[{"answer":"second"}],
           "task_feedback":[{"task_id":"a","workproduct":[{"values":{"entity_final":"Ravenfield Province","metric_a":38}}]},
                            {"task_id":"b","workproduct":[{"values":{"entity_final":"Ravenfield Province","metric_b":266}}]}]}
    reports={p:{"finish_result":{"status":"done","result":text}} for p,text in
             [("a","Ravenfield Province: 38"),("b","Ravenfield Province, 266")]}
    return scene,reports


class PublicGoalTests(unittest.TestCase):
    def test_replay_and_policy(self):
        scene,reports=fixture()
        before=deepcopy(reports)
        proof=replay_public_goal(scene,reports)
        self.assertEqual(proof["status"],"satisfied")
        self.assertEqual(proof["expected"],[{"answer":"second"}])
        self.assertTrue(proof["main_local_recommended"])
        self.assertEqual(reports,before)

    def test_wrong_or_missing_public_evidence_abstains_even_if_gold_unchanged(self):
        for text in ("Ravenfield Province: 267","Another Province: 266","No result",
                     "Ravenfield Province: 266; Ravenfield Province: 267",
                     "Ravenfield Province: 266; preview"):
            with self.subTest(text=text):
                scene,reports=fixture()
                reports["b"]["finish_result"]["result"]=text
                self.assertFalse(replay_public_goal(scene,reports)["completion_supported"])
        scene,reports=fixture()
        reports.pop("b")
        self.assertFalse(replay_public_goal(scene,reports)["completion_supported"])
        scene,reports=fixture()
        scene["macro_graph"]["tasks"][-1]["operator_chain"][1]["input_fields"].reverse()
        self.assertEqual(replay_public_goal(scene,reports)["status"],"goal_operand_order_mismatch")

    def test_explicit_multi_attribute_tuple_list(self):
        r={"finish_result":{"status":"done","result":"Two records were extracted: City of Alderwick (87, 55), City of Westmere (65, 135)."}}
        self.assertEqual(parse_goal_rows(r,["entity_final","metric_a","metric_b"]),
                         [{"entity_final":"City of Alderwick","metric_a":87,"metric_b":55},
                          {"entity_final":"City of Westmere","metric_a":65,"metric_b":135}])
        r["finish_result"]["result"]="Three records were extracted: City of Alderwick (87, 55), City of Westmere (65, 135)."
        self.assertIsNone(parse_goal_rows(r,["entity_final","metric_a","metric_b"]))

    def test_full_input_set_is_not_replaced_by_a_hidden_row(self):
        scene,reports=fixture()
        scene["task_feedback"][1]["workproduct"].append({"values":{"entity_final":"Another Province","metric_b":90}})
        # The missing row is not needed for the numeric result, but this
        # strict first production policy does not assume list completeness.
        self.assertEqual(replay_public_goal(scene,reports)["status"],"public_parent_validation_failed")

    def test_complexity_policy_is_separate_from_replay(self):
        scene,reports=fixture()
        terminal=scene["macro_graph"]["tasks"][-1]
        terminal["source_ids"]=["external"]
        self.assertEqual(replay_public_goal(scene,reports)["status"],"requires_source")
