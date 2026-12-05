"""Regression coverage for closed public goal replay and fail-closed binding."""
import unittest
from copy import deepcopy

from environment.evidence_semantics.public_records import parse_goal_rows
from environment.evidence_semantics.support import replay_public_goal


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


class ObservationSurfaceTests(unittest.TestCase):
    fields = ["entity_final", "observation_id", "observation_year"]

    def parse(self, text):
        return parse_goal_rows({"finish_result":{"status":"done","result":text}}, self.fields)

    def test_quoted_subject_and_suffix(self):
        for head, subject in (
                ("Two observation records match the field 'computational linguistics'", "computational linguistics"),
                ("Two observation records for Harrowgate Township were retrieved", "Harrowgate Township")):
            rows = self.parse(head + ": OBS-A (2025), and OBS-B (2026).")
            self.assertEqual(rows, [{"entity_final":subject,"observation_id":"OBS-A","observation_year":2025},
                                    {"entity_final":subject,"observation_id":"OBS-B","observation_year":2026}])

    def test_complete_numbered_and_bullet_deliveries(self):
        numbered = ("2 distinct observation records were retrieved for Eastford District, spanning years 2025 and 2026.\n"
                    "1. OBS-A (2025)\n2. OBS-B (2026)")
        bullets = ("Two observation records link to Northbridge Valley with years 2025 and 2026.\n\n"
                   "- OBS-A, 2025\n- OBS-B, 2026")
        for text in (numbered,bullets):
            self.assertEqual(len(self.parse(text)),2)
        for text in (numbered.replace("2. OBS-B","3. OBS-B"),
                     numbered.replace("2 distinct","3 distinct"),
                     bullets.replace("2025 and 2026.","2024 and 2026."),
                     bullets.replace("OBS-B","OBS-A"),
                     bullets + "\n- preview"):
            self.assertIsNone(self.parse(text))

    def test_two_entity_ids_require_explicit_order(self):
        fields = ["entity_final","entity_1","entity_2"]
        report = {"finish_result":{"status":"done","result":"City of Bellwater (ENT-A) and ENT-B"},
                  "task_instruction":"Return the values for entity_final, entity_1, and entity_2 from these records."}
        self.assertEqual(parse_goal_rows(report,fields),
                         [{"entity_final":"City of Bellwater","entity_1":"ENT-A","entity_2":"ENT-B"}])
        report["task_instruction"] = "Return entity_final, entity_2, and entity_1."
        self.assertIsNone(parse_goal_rows(report,fields))


def comparison_fixture():
    scene,reports=fixture()
    task=scene["macro_graph"]["tasks"][-1]
    op=task["operator_chain"][1]["goal_operation"]
    op["output"]="higher_source"
    task["operator_chain"][1]["output_field"]="higher_source"
    verification={"id":"v","op":"verify","inputs":["higher_source","a","b"],
                  "output":"conclusion","type":"str","relation":"higher_count"}
    task["operator_chain"].insert(2,{"id":"verify","op":"goal_compute","inputs":["compute"],
                        "goal_operation":verification,"input_fields":["higher_source","metric_a","metric_b"],
                        "output_field":"conclusion"})
    fields={"conclusion":"str","first_count":"int","second_count":"int"}
    task["operator_chain"][-1].update(inputs=["verify"],output_kind="evidence_based_explanation",
                        field_types=fields,bindings={"conclusion":"conclusion","first_count":"metric_a","second_count":"metric_b"})
    spec=scene["problem_spec"]["macro_plan"]["goal_spec"]
    spec["operations"] += [verification,
                           {"op":"source_value","output":"first_count","source_field":"metric_a"},
                           {"op":"source_value","output":"second_count","source_field":"metric_b"}]
    spec["output_spec"]={"kind":"evidence_based_explanation","fields":fields,
                         "bindings":{k:k for k in fields}}
    scene["question"]="Compare the recorded counts and return conclusion, first_count and second_count."
    scene["gold_answer"]=[{"answer":{"conclusion":"second","first_count":38,"second_count":266}}]
    reports["t"]={"task_instruction":"Compare the two values to determine which is higher, then return conclusion, first_count and second_count.",
                  "finish_result":{"status":"done","result":"The count comparison concludes 'first' with a first_count of 38 and a second_count of 266."}}
    return scene,reports


class CorrectiveResolutionTests(unittest.TestCase):
    def test_public_comparison_witness_has_no_gold_dependency(self):
        from environment.evidence_intervention.inspection.public_goal import public_comparison_witness
        scene,reports=comparison_fixture()
        proof=public_comparison_witness(scene,"t",reports)
        self.assertEqual(proof["calculation_operands"],[38,266])
        self.assertEqual(proof["expected"],scene["gold_answer"])
        del scene["gold_answer"]
        del scene["task_feedback"]
        self.assertEqual(public_comparison_witness(scene,"t",reports),proof)
        reports["t"]["finish_result"]["result"]=reports["t"]["finish_result"]["result"].replace("266","267")
        self.assertIsNone(public_comparison_witness(scene,"t",reports))

    def test_current_missing_or_wrong_terminal_can_complete_only_from_valid_public_parents(self):
        from types import SimpleNamespace
        from environment.evidence_semantics.support import assess_completion, validate_public_goal
        scene,reports=comparison_fixture()
        state=SimpleNamespace(scene=scene,tasks={t["task_id"]:t for t in scene["macro_graph"]["tasks"]},
                              public_reports=reports,
                              public_status=lambda tid: (reports[tid].get("finish_result") or {}).get("status","missing"),
                              usable=lambda tid, required=None: tid!="t",
                              visible_discrepancy=lambda tid: "observable mismatch" if tid=="t" else None,
                              nonblocking_report_impact=lambda tid: None,
                              active_public_conflicts=lambda:[],
                              nonblocking_public_conflicts=lambda:[],
                              observable_issues=lambda:[{"task_id":"t","kind":"arithmetic_inconsistency"}])
        scheduling={"repair":["t"],"ready":[],"blocked":[]}
        proof=assess_completion(state,scheduling)
        self.assertIsNotNone(proof)
        self.assertTrue(validate_public_goal(scene,proof))
        self.assertEqual(proof["resolution_engine"],"public_goal_replay")
        self.assertEqual(proof["bypassed_repairs"],["t"])
        reports["t"]["finish_result"]=None
        proof=assess_completion(state,scheduling)
        self.assertTrue(proof["missing_terminal_delivery"])
        self.assertTrue(validate_public_goal(scene,proof))
        reports["b"]["finish_result"]["result"]="Ravenfield Province: 267"
        proof=assess_completion(state,scheduling)
        # Public derivation does not read the hidden workproduct. Independent
        # admission must veto a candidate whose operands/output are wrong.
        self.assertFalse(proof is not None and validate_public_goal(scene,proof))


class ComparisonWitnessScopeTests(unittest.TestCase):
    def test_unsupported_goal_and_incomplete_graph_are_not_anomalies(self):
        from environment.evidence_intervention.inspection.public_goal import public_comparison_witness
        for scene in (
                {},
                {"macro_graph":{"terminal_task_id":"M1"}},
                {"macro_graph":{"terminal_task_id":"M1","tasks":[]}},
                {"problem_spec":{"macro_plan":{"goal_spec":{"operations":[]}}},
                 "macro_graph":{"terminal_task_id":"M1"}},
                {"problem_spec":{"macro_plan":{"goal_spec":{"operations":[]}}},
                 "macro_graph":{"terminal_task_id":"M1","tasks":[{"task_id":"M2"}]}}):
            with self.subTest(scene=scene):
                self.assertIsNone(public_comparison_witness(scene,"M1",{}))

    def test_current_contract_still_detects_actual_mismatch(self):
        from environment.evidence_intervention.inspection.public_goal import public_comparison_witness
        scene,reports=comparison_fixture()
        self.assertIsNotNone(public_comparison_witness(scene,"t",reports))
        self.assertIsNone(public_comparison_witness(scene,"a",reports))


class CompletionSupplyTests(unittest.TestCase):
    def test_comparison_fault_changes_only_bound_conclusion(self):
        from environment.evidence_intervention.inspection.public_goal import (
            comparison_delivery_surface, comparison_fault_surface_available, public_comparison_witness)
        from environment.evidence_intervention.runtime.faults import Fault, run_attempt
        from environment.task_construction.execution.program_ir import Relation
        scene,reports=comparison_fixture()
        task=scene["macro_graph"]["tasks"][-1]
        reports["t"]["finish_result"]["result"]="The count comparison concludes 'second' with a first_count of 38 and a second_count of 266."
        reports["t"]["finish_result"]["summary"]="The second source count is 266. The conclusion is 'second'."
        reports["t"]["trace_summary"]="Retrieved second source count 266."
        self.assertTrue(comparison_fault_surface_available(scene,task,reports))
        parents=[Relation(("entity_final",field),({"values":{"entity_final":"Ravenfield Province",field:val},"support":(pid,)},))
                 for field,val,pid in (("metric_a",38,"a"),("metric_b",266,"b"))]
        # execute_task requires only this source-free boundary and its schema.
        product, runtime=run_attempt(task,parents=parents,sources={},
                                    fault=Fault("t","wrong",atom_kind="computation_error"))
        old=scene["gold_answer"][0]["answer"]
        new=product.rows[0]["values"]["answer"]
        self.assertEqual(new,{**old,"conclusion":"first"})
        self.assertEqual(runtime["delivery_presentation"],"comparison_conclusion")
        changed=comparison_delivery_surface(reports["t"],task,old,new)
        self.assertIn("second source count is 266",changed["finish_result"]["summary"])
        self.assertIn("conclusion is 'first'",changed["finish_result"]["summary"])
        self.assertEqual(changed["trace_summary"],reports["t"]["trace_summary"])
        witness=public_comparison_witness(scene,"t",{**reports,"t":changed})
        self.assertEqual(witness["issue_type"],"I2")
        # Exercise the production delivery adapter, not just its surface helper.
        from types import SimpleNamespace
        from environment.evidence_intervention.reporting.joint_delivery import render_comparison_delivery
        reviewed = {
            "answer_with_provenance": [{"values": {"answer": old}, "source_fact_refs": ["a", "b"]}],
            "finish_result": deepcopy(reports["t"]["finish_result"]),
            "trace_summary": {"narrative": reports["t"]["trace_summary"]},
            "report_authoring": {"status": "accepted"},
        }
        frozen = deepcopy(reviewed)
        delivered, authoring = render_comparison_delivery(
            reports["t"], task, SimpleNamespace(product=product), reviewed,
        )
        self.assertEqual(authoring["status"], "accepted")
        self.assertEqual(delivered["finish_result"], changed["finish_result"])
        self.assertEqual(delivered["trace_summary"], changed["trace_summary"])
        self.assertEqual(reviewed, frozen)
        self.assertEqual(public_comparison_witness(scene, "t", {**reports, "t": delivered}), witness)
        self.assertIsNone(comparison_delivery_surface(reports["t"],task,old,{**new,"second_count":267}))

    def test_attested_list_headers(self):
        for header, fields, body in (
            ("Two biographical measurements were reconciled across two sources:",
             ["entity_final","metric_a","metric_b"],"City of Alderwick (87, 55), and City of Westmere (65, 135)."),
            ("Two biographical entries were successfully aligned, pairing",
             ["entity_final","date_a","date_b"],"City of Alderwick (2025-01-01, 2025-02-01), and City of Westmere (2024-01-01, 2025-01-01).")):
            text=header+" "+body
            self.assertEqual(len(parse_goal_rows({"finish_result":{"status":"done","result":text}},fields)),2)
            self.assertIsNone(parse_goal_rows({"finish_result":{"status":"done","result":text.replace("Two","Three")}},fields))

    def test_completion_priority_spreads_rounds_and_respects_budget(self):
        from environment.evidence_intervention.scenario.single_turn_selection import completion_priority
        rows=[{"candidate_index":i,"question_id":"s"+str(i//2),"feedback_round":3,
               "contrast_priority":3,"candidate_rank":0,
               "action_transition":"complete->complete" if i<4 else "delegate_task->delegate_task"} for i in range(6)]
        picked=completion_priority(rows,budget=2,per_round_cap=1,seed=17)
        self.assertEqual(len(picked),2)
        self.assertEqual(len({r["question_id"] for r in picked}),2)
        self.assertTrue(all(r["candidate_index"]<4 for r in picked))
        self.assertEqual(completion_priority(rows,budget=0,per_round_cap=1,seed=17),[])


class NativeGoalInvarianceTests(unittest.TestCase):
    def example(self, replacement=100):
        from environment.evidence_semantics.report_surface import render_records
        scene, reports = fixture()
        scene["question"] = "Which source has the higher observation count (first or second)? Return one label."
        scene["macro_graph"]["tasks"][0]["source_ids"] = ["metric_a"]
        reports["a"]["finish_result"] = {
            "status": "done",
            "result": render_records([{"values": {"entity_final": "Ravenfield Province", "metric_a": 38},
                                       "source_fact_refs": ["metric_a:F001"]}]),
            "summary": "Record 1: metric a = " + str(replacement) + ".",
        }
        return scene, reports

    def test_same_goal_under_both_public_values(self):
        from environment.evidence_semantics.alternatives import analyze_alternatives
        from environment.evidence_semantics.support import validate_public_goal
        scene, reports = self.example()
        before = deepcopy(reports)
        result = analyze_alternatives(scene, reports, {"a"})
        self.assertEqual(result["outcome"], "invariant")
        proof = result["proof"]
        self.assertTrue(validate_public_goal(scene, proof))
        self.assertEqual(proof["expected"], [{"answer": "second"}])
        self.assertEqual(result["bindings"][0]["observed_values"], [38, 100])
        self.assertEqual(proof["hypotheses"][0]["expected_under_each"],
                         [[{"answer": "second"}], [{"answer": "second"}]])
        self.assertEqual(reports, before)

    def test_crossing_boundary_or_missing_evidence_cannot_prove_invariance(self):
        from environment.evidence_semantics.alternatives import analyze_alternatives
        for replacement in (266, 300):
            scene, reports = self.example(replacement)
            with self.subTest(replacement=replacement):
                self.assertNotEqual(analyze_alternatives(scene, reports, {"a"})["outcome"], "invariant")
        scene, reports = self.example()
        reports["a"]["finish_result"]["summary"] = "Record 1: metric a = 100. Record 1: metric a = 300."
        self.assertNotEqual(analyze_alternatives(scene, reports, {"a"})["outcome"], "invariant")
        scene, reports = self.example()
        reports.pop("b")
        self.assertEqual(analyze_alternatives(scene, reports, {"a"})["outcome"], "unknown")

    def test_exact_count_output_is_sensitive_even_when_comparison_is_invariant(self):
        from environment.evidence_semantics.alternatives import analyze_alternatives
        _, disputed = self.example()
        scene, reports = comparison_fixture()
        scene["macro_graph"]["tasks"][0]["source_ids"] = ["metric_a"]
        reports["a"] = disputed["a"]
        reports.pop("t")
        # The exact counts are part of the typed output, not a keyword
        # guessed from the natural-language question.
        result = analyze_alternatives(scene, reports, {"a"})
        self.assertEqual(result["outcome"], "output_sensitive")

    def test_hidden_values_only_veto_public_invariance_at_admission(self):
        from environment.evidence_semantics.alternatives import analyze_alternatives
        from environment.evidence_semantics.support import validate_public_goal
        scene, reports = self.example()
        result = analyze_alternatives(scene, reports, {"a"})
        self.assertTrue(validate_public_goal(scene, result["proof"]))
        scene["task_feedback"][0]["workproduct"][0]["values"]["metric_a"] = 120
        self.assertEqual(analyze_alternatives(scene, reports, {"a"}), result)
        self.assertFalse(validate_public_goal(scene, result["proof"]))

    def test_retired_single_claim_proof_cannot_render_completion(self):
        from environment.evidence_semantics.completion_contract import completion_template
        _, reports = self.example()
        with self.assertRaisesRegex(ValueError, "completion_requires_public_goal_proof"):
            completion_template({"basis": "public_terminal_goal_invariance",
                                 "completion_supported": True}, reports)

    def test_final_assessment_does_not_repair_the_disputed_report(self):
        from types import SimpleNamespace
        from environment.evidence_semantics.completion_contract import completion_template
        from environment.evidence_semantics.support import assess_completion
        scene, reports = self.example()
        tasks = {t["task_id"]: t for t in scene["macro_graph"]["tasks"]}
        state = SimpleNamespace(
            scene=scene, tasks=tasks, public_reports=reports, current={"a": object(), "b": object()},
            public_report_rounds={"a": 2, "b": 1}, active_public_conflicts=lambda: [],
            public_status=lambda tid: "done" if tid in reports else "not_returned",
            usable=lambda tid, required=None: tid == "b",
            visible_discrepancy=lambda tid: "conflict" if tid == "a" else None,
            nonblocking_report_impact=lambda tid: None,
            observable_issues=lambda: [{"task_id": "a", "kind": "intra_report_conflict",
                                        "issue_type": "I2", "reported_round": 2, "changed_field": "metric_a"}],
        )
        # No terminal result or private operand is available to this decision.
        scheduling = {"repair": ["a"], "ready": [], "blocked": ["t"]}
        before = deepcopy(reports)
        diagnostics = {}
        proof = assess_completion(state, scheduling, diagnostics=diagnostics)
        self.assertEqual(proof["basis"], "public_goal_hypothesis_invariance")
        self.assertEqual(proof["bypassed_repairs"], ["a"])
        self.assertEqual(proof["derived_answer"], "second")
        self.assertEqual(diagnostics["nonblocking_completion"], "public_goal_joint_hypothesis_invariance")
        self.assertIn("disputed values remain unresolved", completion_template(proof, reports)["reasoning"])
        self.assertEqual(reports, before)
        self.assertNotIn("t", state.current)
        self.assertIsNone(assess_completion(state, {**scheduling, "blocked": ["t", "extra"]}))
        state.active_public_conflicts = lambda: [{"kind": "unresolved"}]
        self.assertIsNone(assess_completion(state, scheduling))
