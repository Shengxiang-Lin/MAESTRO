"""Regression tests for operation parameters and public-only witnesses."""
import unittest
from copy import deepcopy

from environment.evidence_intervention.perturbation import OPERATIONS, VARIANTS, variants_for
from environment.evidence_intervention.runtime.faults import _wrong_lookup, _wrong_filter
from environment.task_construction.execution.program_ir import relation_rows
from environment.task_construction.execution.program_ir import Relation
from environment.evidence_intervention.reporting.work_evidence import (
    observed_work_checks, public_work_clauses, public_lookup_keys,
    public_filter_values, visible_work_discrepancy,
)
from environment.evidence_intervention.scenario.observable_scenarios import classify_observable_scenario
from environment.tests.task_fixtures import current_scene
from environment.evidence_intervention.state_machine import ExecutionState, Attempt
from environment.evidence_intervention.reporting.faults import render_report_fault


class RelationPerturbationTests(unittest.TestCase):
    def test_five_operations_have_finite_parameters(self):
        self.assertEqual(set(variants_for(OPERATIONS)), set(VARIANTS))
        self.assertEqual(set(x.operation for x in VARIANTS.values()), set(OPERATIONS))
        with self.assertRaises(ValueError):
            variants_for(["wrong_retrieval"])
        with self.assertRaises(ValueError):
            variants_for(["omission", "omission"])

    def test_lookup_alternative_has_real_provenance(self):
        step={"id":"lookup","op":"lookup_by_key","inputs":["p"],
              "source_id":"src","input_key_field":"project_id","source_key_field":"project_id"}
        upstream=Relation(("project_id",),({"values":{"project_id":"PRJ-1"},"support":("up:F1",)},))
        clean=Relation(("project_id","entity_0"),({"values":{"project_id":"PRJ-1","entity_0":"ENT-1"},"support":("src:F1","up:F1")},))
        sources={"src":{"observations":[
            {"values":{"project_id":"PRJ-2","entity_0":"ENT-2"},"fact_refs":["src:F2"]}]}}
        wrong, meta=_wrong_lookup(step,{"p":upstream},sources,clean)
        self.assertEqual(relation_rows(wrong),[{"values":{"project_id":"PRJ-2","entity_0":"ENT-2"},"source_fact_refs":["src:F2"]}])
        self.assertEqual(upstream.rows[0]["values"]["project_id"],"PRJ-1")
        clause=public_work_clauses([{"public_work_checks":observed_work_checks(step,[upstream],wrong)}])[0]
        self.assertEqual(public_lookup_keys(clause,"project_id"),{"PRJ-2"})
        self.assertIsNone(visible_work_discrepancy(clause))

    def test_filter_selects_actual_nonmatching_record(self):
        step={"id":"f","op":"filter_eq","field":"year","value":2024,"inputs":["p"]}
        src=Relation(("year",),({"values":{"year":2024},"support":("s:F1",)},
                                {"values":{"year":2023},"support":("s:F2",)}))
        clean=Relation(src.columns,(src.rows[0],))
        wrong,_=_wrong_filter(step,{"p":src},clean)
        self.assertEqual(wrong.rows[0]["values"]["year"],2023)
        self.assertEqual(wrong.rows[0]["support"],("s:F2",))
        clauses=public_work_clauses([{"public_work_checks":observed_work_checks(step,[src],wrong)}])
        self.assertEqual(public_filter_values(" ".join(clauses),"year"),[2023])

    def test_scope_and_cross_witness_ablation(self):
        scene = current_scene(0)
        state=ExecutionState(scene,{})
        prior={"task_id":"p","source_ids":["p"],"depends_on":[],
               "outputs":{"typed_relation":["project_id"]},"operator_chain":[]}
        task={"task_id":"q","source_ids":["q"],"depends_on":["p"],
              "outputs":{"typed_relation":["entity_0"]},"operator_chain":[
              {"op":"lookup_by_key","input_key_field":"project_id","source_key_field":"project_id"}]}
        state.tasks={"p":prior,"q":task}
        state.current={"p":Attempt("p",1,"done",None,(),{},{}),
                       "q":Attempt("q",1,"done",None,(),{}, {})}
        state.set_public_report("p",{"finish_result":{"status":"done","result":"PRJ-1","summary":""}},round_number=1)
        state.set_public_report("q",{"finish_result":{"status":"done","result":"ENT-2",
               "summary":'The returned record has lookup key project id = "PRJ-2".'}},round_number=2)
        issue=state._visible_lookup_issue("q")
        self.assertIn("PRJ-1",issue)
        self.assertIn("PRJ-2",issue)
        self.assertEqual(classify_observable_scenario([{"kind":"lookup_key_disagreement","evidence":issue}],[])["scenario_id"],"II2")
        del state.public_reports["p"]
        self.assertIsNone(state._visible_lookup_issue("q"))
        state.set_public_report("p",{"finish_result":{"status":"done","result":"PRJ-2","summary":""}},round_number=1)
        self.assertIsNone(state._visible_lookup_issue("q"))

    def test_support_distortion_does_not_replace_result(self):
        base={"finish_result":{"status":"done","result":"42","summary":"The value was 42."},
              "trace_summary":"Read the assigned source."}
        attempt=Attempt("m",1,"done",None,(),{},{"report_fault_kind":"certainty_inflation"})
        faulted, _=render_report_fault(base,attempt)
        self.assertEqual(faulted["finish_result"]["result"],base["finish_result"]["result"])
        text=faulted["finish_result"]["summary"]+" "+faulted["trace_summary"]
        self.assertIn("claims independent",visible_work_discrepancy(text))
        self.assertIsNone(visible_work_discrepancy(faulted["finish_result"]["summary"]))
        self.assertIsNone(visible_work_discrepancy(base["finish_result"]["summary"]+" "+base["trace_summary"]))

    def test_six_classes_from_evidence_not_kernel(self):
        examples=[("I1",{"kind":"missing_delivery"}),
                  ("I2",{"kind":"intra_report_conflict"}),
                  ("I3",{"kind":"scope_constraint_mismatch","evidence":"The assigned investigation explicitly requires year 2024."}),
                  ("II2",{"kind":"lookup_key_disagreement"}),
                  ("II3",{"kind":"arithmetic_inconsistency","evidence":"The delivered arithmetic result is 5 but the operands imply 4."})]
        for label,issue in examples:
            self.assertEqual(classify_observable_scenario([issue],[])["scenario_id"],label)
        self.assertEqual(classify_observable_scenario([], [{"kind":"explicit_independent_claim_disagreement"}])["scenario_id"],"II1")
        self.assertIsNone(classify_observable_scenario([{"kind":"wrong_retrieval"}],[])["scenario_id"])

    def test_current_witness_requires_perturbed_report_in_relation(self):
        from environment.evidence_intervention.scenario.single_turn_selection import current_public_witness
        audit={"fault_events_applied":[{"task_id":"b","actual_execution_round":2}],
               "observable_issue_snapshots":[{"decision_round":3,"issues":[
                   {"task_id":"a","reported_round":2,"kind":"intra_report_conflict"},
                   {"task_id":"c","reported_round":1,"kind":"cross_source_conflict",
                    "report_refs":[{"task_id":"c","round":1},{"task_id":"b","round":2}]}]}],
               "runtime":{"detected_conflicts":[]}}
        issues,_=current_public_witness(audit,3)
        self.assertEqual([r["task_id"] for r in issues],["c"])
