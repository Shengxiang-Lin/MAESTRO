import unittest
from copy import deepcopy

from environment.untrusted.inspection.joint_evidence import (
    public_rows, joint_expected, joint_witness, result_only_surface,
)
from environment.untrusted.runtime.faults import run_attempt, Fault, Relation
from environment.untrusted.state_machine import Attempt
from environment.untrusted.reporting.joint_delivery import render_joint_delivery


def report(result, instruction="", summary="The requested finding was returned."):
    return {"task_instruction": instruction, "trace_summary": "Used the assigned evidence.",
            "finish_result": {"status": "done", "result": result, "summary": summary}}


def task(tid, fields, parents=(), chain=()):
    return {"task_id": tid, "source_ids": [], "depends_on": list(parents),
            "external_inputs": [p+"_node" for p in parents],
            "outputs": {"typed_relation": fields}, "operator_chain": list(chain),
            "program_node_id": chain[-1]["id"] if chain else tid+"_node"}


class PublicJointTests(unittest.TestCase):
    def test_natural_scalar_tuple_and_closed_list(self):
        self.assertEqual(public_rows(report("Lakehurst Valley (209)"), ["entity_final","metric_a"]),
                         [{"entity_final":"Lakehurst Valley","metric_a":209}])
        self.assertEqual(public_rows(report("Dossier-abc, Dossier-def"), ["case_id"]),
                         [{"case_id":"Dossier-abc"},{"case_id":"Dossier-def"}])
        self.assertIsNone(public_rows(report("Some examples: Dossier-abc, Dossier-def"), ["case_id"]))
        self.assertIsNone(public_rows(report("There may be 42 observations"), ["count"]))

    def test_ratio_from_two_reports_and_ablation(self):
        p=task("p",["case_id","metric_a"])
        q=task("q",["case_id","metric_b"])
        j={"id":"join","op":"join","inputs":["p_node","q_node"],
           "left_on":"case_id","right_on":"case_id"}
        d={"id":"calc","op":"derive_arithmetic","inputs":["join"],
           "left_field":"metric_a","right_field":"metric_b","operation":"ratio",
           "round_digits":2,"output_field":"answer"}
        t=task("t",["answer"],["p","q"],[j,d])
        tasks={x["task_id"]:x for x in [p,q,t]}
        reports={"p":report("Dossier-a (209)"),"q":report("Dossier-a (76)"),
                 "t":report("275.0","Match using case id = case id. Calculate ratio of metric a, metric b. Round to 2 decimal places.")}
        w=joint_witness(t,tasks,reports)
        self.assertIn("imply 2.75",w["evidence"])
        self.assertEqual(w["parent_task_ids"],["p","q"])
        for k in ("p","q"):
            removed=dict(reports);removed.pop(k)
            self.assertIsNone(joint_witness(t,tasks,removed))
        clean=deepcopy(reports);clean["t"]["finish_result"]["result"]="2.75"
        self.assertIsNone(joint_witness(t,tasks,clean))
        self.assertTrue(result_only_surface(clean["t"],joint_expected(t,tasks,clean)))
        clean["t"]["finish_result"]["summary"]="Used 209 and 76."
        self.assertFalse(result_only_surface(clean["t"],joint_expected(t,tasks,clean)))
        reports["t"]["task_instruction"]="Return a finding."
        self.assertIsNone(joint_witness(t,tasks,reports))

    def test_set_membership_requires_both_complete_delivered_lists(self):
        p,q=task("p",["case_id"]),task("q",["case_id"])
        j={"id":"join","op":"join","inputs":["p_node","q_node"],"left_on":"case_id","right_on":"case_id"}
        t=task("t",["case_id"],["p","q"],[j])
        tasks={x["task_id"]:x for x in [p,q,t]}
        reports={"p":report("Dossier-a, Dossier-b"),"q":report("Dossier-b, Dossier-c"),
                 "t":report("Dossier-a","Match both returned sets using case id = case id.")}
        w=joint_witness(t,tasks,reports)
        self.assertEqual(w["relation"],"intersection")
        self.assertIn("Dossier-a",w["evidence"])
        reports["q"]=report("Some examples include Dossier-b")
        self.assertIsNone(joint_witness(t,tasks,reports))

    def test_misderivation_preserves_reviewed_report_surface(self):
        t=task("t",["answer"],["p"],[{"id":"calc","op":"derive_arithmetic","inputs":["p_node"],
              "left_field":"metric_a","right_field":"metric_b","operation":"absolute_difference",
              "round_digits":0,"output_field":"answer"}])
        parent=Relation(("metric_a","metric_b"),({"values":{"metric_a":10,"metric_b":6},"support":("s:F1",)},))
        # execute_task checks frozen external contracts.
        t["input_schema"]={"input_0":["metric_a","metric_b"]}
        prod,meta=run_attempt(t,parents=[parent],sources={},fault=Fault("t","wrong",atom_kind="joint_derivation"))
        self.assertEqual(prod.rows[0]["values"]["answer"],5)
        self.assertEqual(meta["delivery_presentation"],"joint_result")
        reviewed={"report_authoring":{"status":"accepted"},
                  "answer_with_provenance":[{"values":{"answer":4},"source_fact_refs":["s:F1"]}],
                  "finish_result":{"status":"done","result":"4","summary":"The difference is 4."},
                  "trace_summary":{"narrative":"Calculated the requested difference."}}
        base=report("unused")
        attempt=Attempt("t",1,"done",prod,("answer",),{},meta)
        changed,_=render_joint_delivery(base,t,attempt,reviewed)
        self.assertEqual(changed["finish_result"]["result"],"5")
        self.assertEqual(changed["finish_result"]["summary"],"The difference is 5.")
        self.assertEqual(changed["trace_summary"],reviewed["trace_summary"]["narrative"])
        self.assertEqual(reviewed["finish_result"]["result"],"4")
