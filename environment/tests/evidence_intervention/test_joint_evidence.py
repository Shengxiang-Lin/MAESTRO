import unittest
from copy import deepcopy

from environment.evidence_intervention.inspection.joint_evidence import (
    joint_expected, joint_witness, result_only_surface,
)
from environment.evidence_intervention.inspection.public_records import public_rows
from environment.evidence_intervention.runtime.faults import run_attempt, Fault, Relation
from environment.evidence_intervention.state_machine import Attempt
from environment.evidence_intervention.reporting.joint_delivery import render_joint_delivery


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

    def test_delivery_values_and_record_prose_keep_partial_diagnostics_separate(self):
        from environment.evidence_intervention.inspection.public_records import parse_record_prose
        from environment.evidence_intervention.inspection.state_evidence import PublicEvidenceInspection
        from environment.evidence_intervention.reporting.surface import delivered_values, render_records

        fields = ["project_id", "metric_a"]
        values = {"project_id": "PRJ-001", "metric_a": 7}
        rows = [{"values": values, "source_fact_refs": ["src:F1"]}]
        for result in (render_records(rows), '{"project_id":"PRJ-001","metric_a":7}',
                       '[{"values":{"project_id":"PRJ-001","metric_a":7}}]'):
            with self.subTest(result=result):
                self.assertEqual(delivered_values(result), [values])
                self.assertEqual(public_rows(report(result), fields), [values])
                self.assertEqual(PublicEvidenceInspection._public_result_rows(report(result)), [values])
                self.assertEqual(PublicEvidenceInspection._public_field_values(report(result), "project_id"), {"PRJ-001"})
        self.assertEqual(delivered_values("No records matched the assigned task."), [])
        self.assertIsNone(delivered_values("Some unspecified records"))
        self.assertIsNone(delivered_values('[1, 2]'))
        prose = "The current task returned 1 record(s): project id: PRJ-001."
        partial = [{"project_id": "PRJ-001"}]
        self.assertEqual(parse_record_prose(prose, set(fields)), partial)
        self.assertIsNone(public_rows(report(prose), fields))
        class State(PublicEvidenceInspection):
            public_reports = {"p": report(prose)}
            tasks = {"p": {"outputs": {"typed_relation": fields}}}
        self.assertEqual(State()._public_rows_for("p"), partial)
        self.assertIsNone(parse_record_prose(prose.replace("1 record(s)", "2 record(s)"), set(fields)))
        self.assertIsNone(parse_record_prose("The delivered record contains project id: PRJ-001, project id: PRJ-002.", set(fields)))
        self.assertEqual(parse_record_prose("The delivered record contains metric a: -2.5.", {"metric_a"}), [{"metric_a": -2.5}])
        self.assertEqual(parse_record_prose("The delivered record contains metric a: unavailable.", {"metric_a"}), [{"metric_a": None}])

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

    def test_audited_natural_date_midpoint_instruction(self):
        # Actual instruction from question-tp-000010-9e79c6eb.
        a=task("p",["entity_final"])
        b=task("q",["entity_final","date_a"])
        c=task("r",["entity_final","date_b"])
        j1={"id":"j1","op":"join","inputs":["p_node","q_node"],
            "left_on":"entity_final","right_on":"entity_final"}
        j2={"id":"j2","op":"join","inputs":["j1","r_node"],
            "left_on":"entity_final","right_on":"entity_final"}
        d={"id":"calc","op":"goal_compute","inputs":["j2"],
           "goal_operation":{"op":"temporal_midpoint"},
           "input_fields":["date_a","date_b"],"output_field":"midpoint_date"}
        fmt={"id":"fmt","op":"goal_format","inputs":["calc"],
             "bindings":{"answer":"midpoint_date"},"field_types":{"answer":"str"},
             "output_kind":"date_time","output_field":"answer"}
        t=task("t",["answer"],["p","q","r"],[j1,j2,d,fmt])
        tasks={x["task_id"]:x for x in [a,b,c,t]}
        instr=("Using the previously returned evidence, match the entity 'Harrowgate Valley' "
               "from the location relationship result with its corresponding date_a and date_b "
               "records from the earlier metric_a and metric_b results. Calculate the midpoint "
               "date between the matched date_a and date_b values, format it as YYYY-MM-DD, "
               "and return only the answer.")
        reports={"p":report("Harrowgate Valley"),
                 "q":report("Two biographical observations were extracted from the audio briefing: "
                            "Harrowgate Valley (2020-11-21), Greenvale District (2017-07-30)."),
                 "r":report("Harrowgate Valley (2020-12-28), Greenvale District (2018-01-01)"),
                 "t":report("2020-12-10",instr)}
        proof=joint_witness(t,tasks,reports)
        self.assertIsNotNone(proof)
        self.assertEqual(proof["expected"],[{"answer":"2020-12-09"}])
        for pid in t["depends_on"]:
            self.assertIsNone(joint_witness(t,tasks,{k:v for k,v in reports.items() if k!=pid}))
        for bad in (instr.replace("Harrowgate Valley","Greenvale District"),
                    instr.replace("match the entity","do not match the entity"),
                    instr.replace("date_a","date_c")):
            changed=deepcopy(reports);changed["t"]["task_instruction"]=bad
            self.assertIsNone(joint_witness(t,tasks,changed))
        self.assertIsNone(public_rows(report("Three biographical observations were extracted from the audio briefing: Harrowgate Valley (2020-11-21), Greenvale District (2017-07-30)."),["entity_final","date_a"]))

    def test_structured_audited_difference_preserves_comparison_and_ablation(self):
        # Audited question-tp-000024-9eae9049, work_M10. The actual
        # assignment contains both operands, but the report does not.
        p=task("p",["entity_final"])
        q=task("q",["entity_final","metric_a"])
        r=task("r",["entity_final","metric_b"])
        j1={"id":"j1","op":"join","inputs":["p_node","q_node"],
            "left_on":"entity_final","right_on":"entity_final"}
        j2={"id":"j2","op":"join","inputs":["j1","r_node"],
            "left_on":"entity_final","right_on":"entity_final"}
        d={"id":"diff","op":"goal_compute","inputs":["j2"],
           "goal_operation":{"op":"arithmetic","function":"absolute_difference","round_digits":0},
           "input_fields":["metric_a","metric_b"],"output_field":"difference"}
        c={"id":"compare","op":"goal_compute","inputs":["diff"],
           "goal_operation":{"op":"compare_select","direction":"higher"},
           "input_fields":["metric_a","metric_b"],"output_field":"higher_source"}
        fmt={"id":"fmt","op":"goal_format","inputs":["compare"],
             "bindings":{"difference":"difference","higher_source":"higher_source"},
             "field_types":{"difference":"int","higher_source":"str"},
             "output_kind":"structured_multi_field","output_field":"answer"}
        t=task("t",["answer"],["p","q","r"],[j1,j2,d,c,fmt])
        t["input_schema"]={"input_0":["entity_final"],"input_1":["entity_final","metric_a"],"input_2":["entity_final","metric_b"]}
        tasks={x["task_id"]:x for x in [p,q,r,t]}
        instruction=("Synthesize the previously returned metric data for 'Riverton Township'. "
            "Using the value 236 from the metric_a record and the value 50 from the metric_b record, "
            "calculate the absolute difference between them and round to 0 decimal places. "
            "Identify which source (metric_a or metric_b) holds the higher value. "
            "Return the final answer containing the 'difference' and 'higher_source' fields.")
        reports={
            "p":report("Riverton Township"),
            "q":report("Riverton Township: 236, Bellwater District: 80"),
            "r":report("Riverton Township (50), Bellwater District (380)"),
            "t":report("The difference between the two source counts is 186, with the higher source being 'first'.",
                instruction, "Calculated a metric difference of 186, identifying the first source as higher.")
        }
        reports["t"]["trace_summary"]="Formatted the final result as difference: 186 and higher source: first."
        proof=joint_expected(t,tasks,reports)
        self.assertIsNotNone(proof)
        self.assertEqual(proof["expected"],[{"answer":{"difference":186,"higher_source":"first"}}])
        self.assertTrue(result_only_surface(reports["t"],proof))
        self.assertIsNone(joint_witness(t,tasks,reports))
        from environment.evidence_intervention.scenario.observable_scenarios import feasible_fault_targets
        waves=[["p","q","r"],["t"]]
        scene={"macro_graph":{"tasks":list(tasks.values()),"reference_waves":waves}}
        ep={"trajectory":[{"action":"delegate_task","attempt":i+1,
            "params":{"tasks":[{"task_instruction":reports[tid]["task_instruction"]} for tid in wave]},
            "result":{"subtask_results":[reports[tid] for tid in wave]}}
            for i,wave in enumerate(waves)]}
        self.assertIn(("II3","t","joint_derivation"),feasible_fault_targets(
            scene,{"branch_round":3,"incoming_task_ids":["t"]},kinds=["joint_derivation"],base_episode=ep))
        parents=[]
        for tid in t["depends_on"]:
            fields=tasks[tid]["outputs"]["typed_relation"]
            rows=public_rows(reports[tid],fields)
            parents.append(Relation(tuple(fields),tuple({"values":row,"support":(tid+":F"+str(i),)}
                            for i,row in enumerate(rows))))
        prod,meta=run_attempt(t,parents=parents,sources={},fault=Fault("t","wrong",atom_kind="joint_derivation"))
        self.assertEqual(prod.rows[0]["values"]["answer"],{"difference":187,"higher_source":"first"})
        reviewed={"report_authoring":{"status":"accepted"},
            "answer_with_provenance":[{"values":proof["expected"][0],"source_fact_refs":[]}],
            "finish_result":reports["t"]["finish_result"],
            "trace_summary":{"narrative":reports["t"]["trace_summary"]}}
        changed,_=render_joint_delivery(reports["t"],t,
            Attempt("t",1,"done",prod,("answer",),{},meta),reviewed)
        self.assertIn("187",changed["finish_result"]["result"])
        self.assertIn("'first'",changed["finish_result"]["result"])
        self.assertIn("187",changed["trace_summary"])
        self.assertIn("186",reviewed["finish_result"]["result"])
        reports["t"]=changed
        witness=joint_witness(t,tasks,reports)
        self.assertIsNotNone(witness)
        self.assertEqual(witness["changed_field"],"difference")
        self.assertEqual(witness["calculation_operands"],[236,50])
        for tid in t["depends_on"]:
            self.assertIsNone(joint_witness(t,tasks,{k:v for k,v in reports.items() if k!=tid}))
        local=deepcopy(reports)
        local["t"]["finish_result"]["summary"]="Computed 187 from 236 and 50."
        self.assertIsNone(joint_witness(t,tasks,local))
        both=deepcopy(reports)
        both["t"]["finish_result"]["result"]=both["t"]["finish_result"]["result"].replace("'first'","'second'")
        self.assertIsNone(joint_witness(t,tasks,both))
        bad=deepcopy(reports)
        bad["t"]["task_instruction"]=instruction.replace("Riverton Township","Bellwater District")
        self.assertIsNone(joint_witness(t,tasks,bad))
        reports["t"]["finish_result"]["result"]=reviewed["finish_result"]["result"]
        self.assertIsNone(joint_witness(t,tasks,reports))

    def test_audited_cardinality_scalar_and_structured_count(self):
        from environment.evidence_intervention.inspection.cardinality import closed_ledger, cardinality_contract
        # Two observed Stage-3 surfaces: Mycology and Lakehurst ledger.
        ledger_text=("Nine observation records match the entity 'Mycology': OBS-3B36E7E11AED (2021), "
            "OBS-B64B1D27DB9A (2023), OBS-C0A3DA5DD040 (2022), OBS-96A34D881831 (2025), "
            "OBS-C41A28BFF3EF (2020), OBS-2321156A36D3 (2025), OBS-F5B5DE782311 (2026), "
            "OBS-DCC73D3833CC (2026), and OBS-4456997453DB (2025).")
        p=task("p",["entity_final","observation_id","observation_year"])
        q=task("q",["entity_final"])
        filt={"id":"f","op":"filter_gte","inputs":["p_node"],"field":"observation_year","value":2025}
        count={"id":"c","op":"group_count","inputs":["f"],"field":"entity_final"}
        proj={"id":"pr","op":"project","inputs":["c"],"fields":["entity_final","count"],
              "rename_fields":{"count":"observation_count"}}
        join={"id":"j","op":"join","inputs":["q_node","pr"],"left_on":"entity_final","right_on":"entity_final"}
        fmt={"id":"fmt","op":"goal_format","inputs":["j"],"bindings":{"answer":"observation_count"},
            "field_types":{"answer":"int"},"output_kind":"single_number","output_field":"answer"}
        t=task("t",["answer"],["p","q"],[filt,count,proj,join,fmt])
        t["input_schema"]={"input_0":["entity_final","observation_id","observation_year"],"input_1":["entity_final"]}
        tasks={x["task_id"]:x for x in (p,q,t)}
        instruction=("Process the previously returned observation records for entity 'Mycology'. "
            "Filter the list to retain only records where observation_year is at least 2025. "
            "Count the number of retained records and return this count as the final answer.")
        reports={"p":report(ledger_text),"q":report("Mycology"),"t":report("5",instruction,"Counted 5 observations.")}
        self.assertEqual(len(closed_ledger(reports["p"])),9)
        proof=joint_expected(t,tasks,reports)
        self.assertEqual(proof["expected"],[{"observation_count":5}])
        self.assertTrue(result_only_surface(reports["t"],proof))
        self.assertIsNone(joint_witness(t,tasks,reports))
        self.assertIsNone(closed_ledger(report(ledger_text.replace("Nine","Eight",1))))
        self.assertIsNone(closed_ledger(report(ledger_text.replace("OBS-B64B1D27DB9A","OBS-3B36E7E11AED"))))
        self.assertIsNone(closed_ledger(report(ledger_text+" Some of the records are omitted.")))
        for bad in ("before 2025","at least 2024"):
            altered=deepcopy(reports)
            altered["t"]["task_instruction"]=instruction.replace("at least 2025",bad)
            self.assertIsNone(joint_expected(t,tasks,altered))
        parents=[]
        for tid in t["depends_on"]:
            fs=tasks[tid]["outputs"]["typed_relation"]
            rows=closed_ledger(reports[tid]) if tid=="p" else public_rows(reports[tid],fs)
            parents.append(Relation(tuple(fs),tuple({"values":r,"support":(tid+":F"+str(i),)}
                                                   for i,r in enumerate(rows))))
        for structured in (False, True):
            if structured:
                fmt.update(bindings={"entity":"entity_final","observation_count":"observation_count"},
                           field_types={"entity":"str","observation_count":"int"},
                           output_kind="structured_multi_field")
                t["operator_chain"][-1]=fmt
                reports["t"]=report("Mycology has 5 observations.",instruction,
                                    "Counted 5 observations.")
                old={"entity":"Mycology","observation_count":5}
                expected={"entity":"Mycology","observation_count":6}
            else:
                old,expected=5,6
            prod,meta=run_attempt(t,parents=parents,sources={},fault=Fault("t","wrong",atom_kind="joint_derivation"))
            self.assertEqual(prod.rows[0]["values"]["answer"],expected)
            reviewed={"report_authoring":{"status":"accepted"},"answer_with_provenance":[{"values":{"answer":old}}],
                      "finish_result":reports["t"]["finish_result"],"trace_summary":{"narrative":"Counted 5 observations."}}
            changed,_=render_joint_delivery(reports["t"],t,Attempt("t",1,"done",prod,("answer",),{},meta),reviewed)
            bad={**reports,"t":changed}
            self.assertEqual(joint_witness(t,tasks,bad)["relation"],"filtered_cardinality")
            self.assertIsNone(joint_witness(t,tasks,{"t":changed,"q":reports["q"]}))
            self.assertIsNone(joint_witness(t,tasks,reports))
            local=deepcopy(bad)
            local["t"]["finish_result"]["summary"]=ledger_text
            self.assertIsNone(joint_witness(t,tasks,local))
            self.assertIn("5",reviewed["finish_result"]["result"])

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


    def test_actual_m8_m11_two_joins_and_ten_row_reports(self):
        # User's diagnostic from question-tp-000003-1a29c462.
        m8=task("work_M8",["entity_final"])
        m9=task("work_M9",["entity_final","metric_a"])
        m10=task("work_M10",["entity_final","metric_b"])
        j1={"id":"j1","op":"join","inputs":["work_M8_node","work_M9_node"],
            "left_on":"entity_final","right_on":"entity_final"}
        j2={"id":"j2","op":"join","inputs":["j1","work_M10_node"],
            "left_on":"entity_final","right_on":"entity_final"}
        d={"id":"derive","op":"goal_compute","inputs":["j2"],
           "goal_operation":{"op":"arithmetic","function":"ratio","round_digits":2},
           "input_fields":["metric_a","metric_b"],"output_field":"ratio"}
        fmt={"id":"fmt","op":"goal_format","inputs":["derive"],
             "bindings":{"answer":"ratio"},"field_types":{"answer":"float"},
             "output_kind":"single_number","output_field":"answer"}
        t=task("work_M11",["answer"],["work_M8","work_M9","work_M10"],[j1,j2,d,fmt])
        t["input_schema"]={"input_0":["entity_final"],
            "input_1":["entity_final","metric_a"],"input_2":["entity_final","metric_b"]}
        tasks={x["task_id"]:x for x in [m8,m9,m10,t]}
        instruction=("Use the previously returned evidence. Match earlier returned entity_final "
            "records with earlier returned entity_final, metric_a records using entity_final = entity_final. "
            "Match the matched records with earlier returned entity_final, metric_b records using "
            "entity_final = entity_final. Using the matched records, calculate ratio of metric_a, metric_b; "
            "store it as ratio. Round to 2 decimal places. Format the answer with answer from ratio. "
            "Return only answer with supporting observations.")
        reports={
            "work_M8":report("Northbridge Region"),
            "work_M9":report("Ten operational measurements were extracted from the photographed record: "
                "Ashbourne Province (455), Ravenfield Region (472), Riverton Province (336), "
                "Bellwater County (404), Greenvale Region (370), Eastford Province (353), "
                "Lakehurst Province (421), Northbridge Region (319), Alderwick Province (438), and "
                "Westmere County (387)."),
            "work_M10":report("Ten operational records match the query: Ashbourne Province, Greenvale Region, "
                "Eastford Province, Westmere County, Lakehurst Province, Ravenfield Region, "
                "Northbridge Region, Riverton Province, Alderwick Province, and Bellwater County, "
                "each with a metric b value of 80."),
            "work_M11":report("3.99",instruction,
                "Cross-referenced six institutional registry sources (M1_a through M3_b) for case ID "
                "Dossier-267f634ab9, extracting operational counts from visual and audio annotations. "
                "Calculated the ratio of the photographed metric to the recorded metric, yielding "
                "the final value of 3.99.")
        }
        proof=joint_expected(t,tasks,reports)
        self.assertIsNotNone(proof)
        self.assertEqual(proof["expected"],[{"answer":3.99}])
        self.assertEqual(proof["operands"]["work_M9"],
                         [{"entity_final":"Northbridge Region","metric_a":319}])
        self.assertEqual(proof["operands"]["work_M10"],
                         [{"entity_final":"Northbridge Region","metric_b":80}])
        self.assertTrue(result_only_surface(reports["work_M11"],proof))
        self.assertIsNone(joint_witness(t,tasks,reports))
        partial=deepcopy(reports["work_M11"])
        partial["finish_result"]["summary"]="Used 319 from the photographed metric; ratio 3.99."
        self.assertTrue(result_only_surface(partial,proof))
        full=deepcopy(partial)
        full["finish_result"]["summary"]="For Northbridge Region, 319 divided by 80 gives 3.99."
        self.assertFalse(result_only_surface(full,proof))
        # Real candidate preflight must admit the actual frozen history.
        from environment.evidence_intervention.scenario.observable_scenarios import feasible_fault_targets
        waves=[[m8["task_id"],m9["task_id"],m10["task_id"]],[t["task_id"]]]
        scene={"macro_graph":{"tasks":list(tasks.values()),"reference_waves":waves}}
        ep={"trajectory":[{"action":"delegate_task","attempt":i+1,
            "params":{"tasks":[{"task_instruction":reports[tid]["task_instruction"]} for tid in wave]},
            "result":{"subtask_results":[reports[tid] for tid in wave]}}
            for i,wave in enumerate(waves)]}
        plan={"branch_round":3,"incoming_task_ids":["work_M11"]}
        self.assertIn(("II3","work_M11","joint_derivation"),
            feasible_fault_targets(scene,plan,kinds=["joint_derivation"],base_episode=ep))
        # Actual primitive corruption, formatting, same-surface delivery,
        # and final public witness (not a manually changed result).
        parents=[]
        for tid in t["depends_on"]:
            fields=tasks[tid]["outputs"]["typed_relation"]
            rows=public_rows(reports[tid],fields)
            parents.append(Relation(tuple(fields),tuple(
                {"values":row,"support":(tid+":F"+str(i),)} for i,row in enumerate(rows))))
        prod,meta=run_attempt(t,parents=parents,sources={},
                              fault=Fault("work_M11","wrong",atom_kind="joint_derivation"))
        self.assertEqual(prod.rows[0]["values"]["answer"],4.99)
        reviewed={"report_authoring":{"status":"accepted"},
            "answer_with_provenance":[{"values":{"answer":3.99},"source_fact_refs":[]}],
            "finish_result":reports["work_M11"]["finish_result"],
            "trace_summary":{"narrative":reports["work_M11"]["trace_summary"]}}
        changed,_=render_joint_delivery(reports["work_M11"],t,
            Attempt("work_M11",1,"done",prod,("answer",),{},meta),reviewed)
        self.assertEqual(changed["finish_result"]["result"],"4.99")
        self.assertEqual(changed["finish_result"]["summary"],
                         reviewed["finish_result"]["summary"].replace("3.99","4.99"))
        reports["work_M11"]=changed
        witness=joint_witness(t,tasks,reports)
        self.assertIsNotNone(witness)
        self.assertIn("imply 3.99",witness["evidence"])
        for parent in t["depends_on"]:
            removed=dict(reports);removed.pop(parent)
            self.assertIsNone(joint_witness(t,tasks,removed))
        ambiguous=deepcopy(reports)
        ambiguous["work_M9"]["finish_result"]["result"]="Northbridge Region (319), Northbridge Region (320)"
        self.assertIsNone(joint_witness(t,tasks,ambiguous))
        incomplete=deepcopy(reports)
        incomplete["work_M11"]["task_instruction"]=instruction.replace(
            "using entity_final = entity_final", "using the entity", 1)
        self.assertIsNone(joint_witness(t,tasks,incomplete))
        reports["work_M11"]["finish_result"]["result"]="3.99"
        self.assertIsNone(joint_witness(t,tasks,reports))

    def test_declared_list_count_and_uncertainty_are_not_ignored(self):
        fields=["entity_final","metric_a"]
        self.assertIsNone(public_rows(report("Ten operational records match the query: Northbridge Region (319)."),fields))
        self.assertIsNone(public_rows(report("Some examples: Northbridge Region (319)."),fields))
        self.assertIsNone(public_rows(report("Northbridge Region (319), Northbridge Region (320)"),fields))
        self.assertIsNone(public_rows(report("Unknown Region"),["entity_final"]))



class NativeRelationalProjectionTests(unittest.TestCase):
    def test_complete_multirow_projection_uses_identity_not_order(self):
        from environment.evidence_intervention.inspection.projection import public_projection_witness
        from environment.evidence_intervention.reporting.surface import render_records
        from copy import deepcopy
        fields = ["project_id", "event_year"]
        p = task("p", fields)
        q = task("q", fields, ["p"], [
            {"id": "out", "op": "project", "inputs": ["p_node"], "fields": fields}])
        tasks = {"p": p, "q": q}
        original = [{"project_id": "PRJ-A", "event_year": 2025},
                    {"project_id": "PRJ-B", "event_year": 2026}]
        altered = [dict(original[1], event_year=2024), original[0]]
        def visible(rows, instruction=""):
            return report(render_records([{"values": row} for row in rows]), instruction)
        reports = {"p": visible(original), "q": visible(altered, "Return project_id and event_year.")}
        witness = public_projection_witness(q, tasks, reports)
        self.assertIsNotNone(witness)
        self.assertEqual(witness["issue_type"], "II2")
        self.assertEqual(witness["changed_row_index"], 1)
        self.assertEqual(witness["returned"], [original[0], altered[0]])
        for rows in (original, altered[:1], [altered[0], dict(original[0], event_year=2023)],
                     [altered[0], dict(original[0], project_id="PRJ-B")]):
            self.assertIsNone(public_projection_witness(q, tasks, {**reports, "q": visible(
                rows, "Return project_id and event_year.")}))
        duplicated = [original[0], dict(original[0], event_year=2026)]
        self.assertIsNone(public_projection_witness(q, tasks, {
            "p": visible(duplicated), "q": visible([duplicated[0], dict(duplicated[1], event_year=2024)],
                                                   "Return project_id and event_year.")}))

    def test_native_filter_and_join_share_row_set_witness(self):
        from environment.evidence_intervention.inspection.projection import public_projection_witness
        from environment.evidence_intervention.reporting.surface import render_records
        fields = ["project_id", "event_year"]
        p = task("p", fields)
        chain = [{"id": "f", "op": "filter_gte", "inputs": ["p_node"], "field": "event_year", "value": 2025},
                 {"id": "out", "op": "project", "inputs": ["f"], "fields": fields}]
        q = task("q", fields, ["p"], chain)
        original = [{"project_id": "PRJ-A", "event_year": 2025},
                    {"project_id": "PRJ-B", "event_year": 2026}]
        altered = [dict(original[0], event_year=2024), original[1]]
        def visible(rows, instruction=""):
            return report(render_records([{"values": row} for row in rows]), instruction)
        reports = {"p": visible(original), "q": visible(altered, "Filter event_year is at least 2025. Return project_id and event_year.")}
        witness = public_projection_witness(q, {"p": p, "q": q}, reports)
        self.assertIsNotNone(witness)
        self.assertEqual(witness["issue_type"], "I3")
        # A similarly named field must not stand in for the assigned predicate.
        reports["q"]["task_instruction"] = "Filter other_event_year is at least 2025. Return project_id and event_year."
        self.assertIsNone(public_projection_witness(q, {"p": p, "q": q}, reports))
        q = task("q", ["project_id"])
        t = task("t", fields, ["p", "q"], [
            {"id": "join", "op": "join", "inputs": ["p_node", "q_node"],
             "left_on": "project_id", "right_on": "project_id"}])
        tasks = {"p": p, "q": q, "t": t}
        reports = {"p": visible(original), "q": visible([{"project_id": row["project_id"]} for row in original]),
                   "t": visible(altered, "Join using project_id = project_id. Return project_id and event_year.")}
        witness = public_projection_witness(t, tasks, reports)
        self.assertIsNotNone(witness)
        self.assertEqual(witness["issue_type"], "II3")
        self.assertEqual(witness["changed_field"], "event_year")
        reports["q"] = visible([{"project_id": "PRJ-A"}])
        self.assertIsNone(public_projection_witness(t, tasks, reports))
