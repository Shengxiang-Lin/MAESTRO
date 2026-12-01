"""Exact public contextual records and single-attribute witness regressions."""
import unittest
from copy import deepcopy

from environment.trusted.subagent.catalog_context import (
    render_catalog, parse_catalog, validate_catalog_publication,
)
from environment.untrusted.inspection.contextual_issues import (
    contextual_issues, contextual_mutations, apply_contextual_mutation,
)


class ContextualWitnessTests(unittest.TestCase):
    def fixture(self):
        p = {"subject_field": "project_id", "subject": "P1", "source_fact_ref": "entity_index:F1",
             "values": {"catalog_section": "General catalog", "catalog_revision": 3,
                        "document_pages": 20, "indexed_pages": 12}, "reference_relations": []}
        c = {"subject_field": "project_id", "subject": "P1", "source_fact_ref": "project_ref:F1",
             "values": {"catalog_section": "General catalog", "catalog_revision": 6,
                        "document_pages": 15, "indexed_pages": 8},
             "reference_relations": [{"parent_source": "entity_index", "parent_fact_ref": "entity_index:F1",
                                     "referenced_revision": 3, "combined_indexed_pages": 20}]}
        def report(tid, row):
            return {"macro_task_id": tid, "finish_result": {"status": "done", "result": "unchanged goal result",
                        "summary": "Returned the requested identifier.\n" + render_catalog([row])},
                    "catalog_records": [row], "report_authoring": {"catalog_records_published": 1}}
        return {"p": report("p", p), "c": report("c", c)}, {"p": {"depends_on": []}, "c": {"depends_on": ["p"]}}

    def test_all_six_are_observable_and_do_not_modify_handoff(self):
        reports, tasks = self.fixture()
        self.assertEqual(contextual_issues(reports, tasks, "c"), [])
        variants = contextual_mutations(reports["c"])
        self.assertEqual({m["scenario"] for m in variants}, {"I1", "I2", "I3", "II1", "II2", "II3"})
        before = deepcopy(reports)
        for mutation in variants:
            changed = apply_contextual_mutation(reports["c"], mutation)
            self.assertEqual(changed["finish_result"]["result"], reports["c"]["finish_result"]["result"])
            self.assertEqual(changed["finish_result"]["status"], "done")
            branch = {**reports, "c": changed}
            issues = contextual_issues(branch, tasks, "c")
            self.assertEqual([x["issue_type"] for x in issues], [mutation["scenario"]])
            if mutation["scenario"].startswith("II"):
                self.assertEqual(contextual_issues({"c": changed}, tasks, "c"), [])
                self.assertEqual(issues[0]["parent_task_ids"], ["p"])
        self.assertEqual(reports, before)

    def test_publication_detects_missing_or_forged_context(self):
        reports, _ = self.fixture()
        c = reports["c"]
        validate_catalog_publication(c, c["catalog_records"])
        self.assertEqual(parse_catalog(c["finish_result"]["summary"])["records"], c["catalog_records"])
        bad = apply_contextual_mutation(c, contextual_mutations(c)[0])
        with self.assertRaisesRegex(ValueError, "catalog_context_drift"):
            validate_catalog_publication(bad, c["catalog_records"])
        bad["finish_result"]["summary"] = "Returned."
        with self.assertRaisesRegex(ValueError, "catalog_context_drift"):
            validate_catalog_publication(bad, c["catalog_records"])

    def test_reference_comparison_requires_same_scope_and_received_parent(self):
        reports, tasks = self.fixture()
        mutation = next(m for m in contextual_mutations(reports["c"]) if m["scenario"] == "II3")
        reports["c"] = apply_contextual_mutation(reports["c"], mutation)
        reports["p"]["finish_result"]["summary"] = reports["p"]["finish_result"]["summary"].replace('"subject":"P1"', '"subject":"P2"')
        self.assertEqual(contextual_issues(reports, tasks, "c"), [])


    def test_generated_scene_contextual_fault_replays_through_shared_decision(self):
        self._check_generated_scene_contextual_faults(typed_profile=False)

    def test_generated_typed_scene_contextual_fault_replays_through_shared_decision(self):
        self._check_generated_scene_contextual_faults(typed_profile=True)

    def _check_generated_scene_contextual_faults(self, *, typed_profile):
        from environment.tests.question_fixtures import current_scene
        from environment.schema import digest
        from environment.generate_question.planning.task_plan import SALT
        from environment.generate_question.planning.contextual_evidence import contextual_evidence_plan, typed_contextual_evidence_plan
        from environment.generate_question.auditing.quality import compile_and_validate
        from environment.trusted.subagent.realize import realize_scene
        from environment.trusted.subagent.report_rendering import code_owned_result
        from environment.trusted.main.trajectory_builder import build_episode
        from environment.untrusted.trajectory_builder import build_faulted_decision
        from environment.untrusted.runtime.faults import Fault
        from environment.untrusted.inspection.decision_impact import decision_impact
        from environment.untrusted.decision_reward_replay import replay_reward_states
        from environment.untrusted.scenario.observable_scenarios import feasible_fault_targets
        from environment.untrusted.inspection.contextual_issues import KERNEL_SCENARIOS, kernel_mutations
        from environment.untrusted.review_pipeline import author_branch_reports, author_branch_main

        old = current_scene(0)
        spec = deepcopy(old["problem_spec"])
        spec["macro_plan"]["contextual_evidence_plan"] = (
            typed_contextual_evidence_plan(spec["macro_plan"], spec["seed"], spec["ordinal"])
            if typed_profile else contextual_evidence_plan(spec["macro_plan"]))
        spec["knowledge_contract_hash"] = digest(spec["macro_plan"], spec["knowledge_witness"],
                                                 spec["seed"], spec["ordinal"], SALT)
        scene = compile_and_validate(spec, old["question"])
        reports = []
        for row in realize_scene(scene)["macro_tasks"]:
            catalog = row.get("catalog_records", [])
            finish = {"status": "done", "result": code_owned_result(row),
                      "summary": "Returned the requested source records."}
            if catalog:
                finish["summary"] += "\n" + render_catalog(catalog)
            reports.append({**row, "finish_result": finish, "report_authoring": {
                "status": "accepted", **({"catalog_records_published": len(catalog)} if catalog else {})}})
        clean, _, _, status = build_episode(scene, reports)
        self.assertEqual(status["status"], "accepted", status)
        waves = scene["macro_graph"]["reference_waves"]
        paired = [r for r in reports if any(c["reference_relations"] for c in r.get("catalog_records", []))]
        self.assertTrue(paired)
        # Check the actual earlier-parent pair, not a synthetic isolated report.
        report = paired[0]
        tid = report["macro_task_id"]
        wave = next(i for i, w in enumerate(waves) if tid in w)
        branch_round = wave + 2
        feasible = feasible_fault_targets(scene, {"branch_round": branch_round,
             "incoming_task_ids": waves[wave]}, kinds=list(KERNEL_SCENARIOS), base_episode=clean)
        self.assertEqual({scenario for scenario, t, _ in feasible if t == tid}, set(KERNEL_SCENARIOS.values()))
        for kind, scenario in KERNEL_SCENARIOS.items():
            with self.subTest(scenario=scenario):
                variants = kernel_mutations(report, kind)
                # For inter-report variants choose a record with an actual parent reference.
                index = next(i for i, m in enumerate(variants)
                             if (not scenario.startswith("II") or report["catalog_records"][m["record_index"]]["reference_relations"])
                             and (not typed_profile or m["path"][-1] not in {"event_year","event_status","project_name","event_name"}))
                episode, _, audit = build_faulted_decision(scene, reports, clean,
                    branch_round=branch_round, faults=[Fault(tid, "report", atom_kind=kind, variant_index=index)])
                self.assertEqual(audit["outcome"], "single_turn_planned", audit.get("stopped_reason"))
                self.assertEqual(decision_impact(clean, episode, audit), "goal_preserving")
                witness = audit["observable_issue_snapshots"][0]["issues"]
                self.assertTrue(any(x["issue_type"] == scenario and x.get("goal_impact", {}).get("basis")
                                    == "public_disjoint_catalog_context" for x in witness))
                self.assertEqual(replay_reward_states(scene, episode, audit), audit["decision_reward_states"])
                reviewed, revised = author_branch_reports(scene, reports, episode, audit)
                final, turns, final_audit = author_branch_main(scene, reviewed, revised)
                self.assertEqual(final_audit["outcome"], "single_turn_accepted")
                self.assertEqual(len(turns), 1)
                self.assertEqual(decision_impact(clean, final, final_audit), "goal_preserving")


    def test_typed_profiles_all_six_and_history_ablation(self):
        from environment import typed_evidence as typed
        for profile in typed.PROFILES:
            with self.subTest(profile=profile):
                parent = {"subject_field":"project_id","subject":"P1","source_fact_ref":"entity_index:F1",
                          "profile":profile,"values":typed.materialize_values(profile,7,22,{}),"reference_relations":[]}
                child = {"subject_field":"project_id","subject":"P1","source_fact_ref":"project_ref:F1",
                         "profile":profile,"values":typed.materialize_values(profile,7,49,{}),"reference_relations":[]}
                child["reference_relations"]=[typed.reference_record(parent,child)]
                tasks={"p":{"depends_on":[]},"c":{"depends_on":["p"]}}
                reports={tid:{"finish_result":{"status":"done","result":"unchanged","summary":render_catalog([row])}}
                         for tid,row in [("p",parent),("c",child)]}
                self.assertIsNotNone(parse_catalog(reports["c"]["finish_result"]["summary"]))
                self.assertEqual(contextual_issues(reports,tasks,"c"),[])
                variants=contextual_mutations(reports["c"])
                self.assertEqual({m["scenario"] for m in variants},{"I1","I2","I3","II1","II2","II3"})
                for mutation in variants:
                    altered=apply_contextual_mutation(reports["c"],mutation)
                    issues=contextual_issues({**reports,"c":altered},tasks,"c")
                    self.assertEqual([i["issue_type"] for i in issues],[mutation["scenario"]])
                    self.assertEqual(altered["finish_result"]["result"],"unchanged")
                    if mutation["scenario"].startswith("II"):
                        self.assertEqual(contextual_issues({"c":altered},tasks,"c"),[])
                self.assertNotIn("indexed_pages",reports["c"]["finish_result"]["summary"])

    def test_native_year_witness_not_an_impact_label(self):
        from environment import typed_evidence as typed
        row={"subject_field":"event_id","subject":"EVT1","source_fact_ref":"event_ledger:F1",
             "profile":"timeline","values":typed.materialize_values("timeline",1,12,{"event_year":2025}),
             "reference_relations":[]}
        report={"finish_result":{"status":"done","result":"unchanged","summary":render_catalog([row])}}
        tasks={"t":{"depends_on":[]}}
        mutation=next(m for m in contextual_mutations(report) if m["path"][-1]=="event_year" and m["scenario"]=="I2")
        altered=apply_contextual_mutation(report,mutation)
        witness=contextual_issues({"t":altered},tasks,"t")[0]
        self.assertEqual(witness["field"],"event_year")
        self.assertEqual(witness["issue_type"],"I2")
        base={"question":"Find the organizer of this event.","macro_graph":{"tasks":[
                {"outputs":{"typed_relation":["entity_0"]},"input_schema":{},
                 "operator_chain":[{"op":"project","fields":["entity_0"]}]}]}}
        relevant=deepcopy(base)
        relevant["macro_graph"]["tasks"][0]["operator_chain"].insert(0,
            {"op":"filter_gte","field":"event_year","value":2025})
        self.assertFalse(typed.field_used_by_goal(base,set(witness["affected_fields"])))
        self.assertTrue(typed.field_used_by_goal(relevant,set(witness["affected_fields"])))
        self.assertTrue(typed.field_used_by_goal({**base,"question":"Find the organizer after 2024."},
                                               set(witness["affected_fields"])))


    def test_real_goal_contrast_year_pair(self):
        """Two genuinely compiled goals, the same native I2 witness, opposite actions."""
        from environment.tests.question_fixtures import current_scene
        from environment.schema import digest
        from environment.generate_question.planning.task_plan import SALT
        from environment.generate_question.planning.contextual_evidence import typed_contextual_evidence_plan
        from environment.generate_question.auditing.quality import compile_and_validate
        from environment.trusted.subagent.realize import realize_scene
        from environment.trusted.subagent.report_rendering import code_owned_result
        from environment.trusted.main.trajectory_builder import build_episode
        from environment.untrusted.trajectory_builder import build_faulted_decision
        from environment.untrusted.runtime.faults import Fault
        from environment.untrusted.inspection.contextual_issues import kernel_mutations
        from environment.untrusted.inspection.decision_impact import decision_impact
        from environment.untrusted.scenario.single_turn_selection import current_public_witness
        from environment.untrusted.decision_reward_replay import replay_reward_states
        from environment.maintenance.goal_contrast_pairs import contrast_key, match_candidates
        from environment.typed_evidence import field_used_by_goal

        rows={"goal_preserving":[],"goal_disrupting":[]}
        debug=[]
        for i in range(48):
            old=current_scene(i)
            spec=deepcopy(old["problem_spec"])
            plan=spec["macro_plan"]
            if plan["mode"]!="event":
                continue
            expected="goal_disrupting" if plan["condition"]["field"]=="event_year" else "goal_preserving"
            plan["contextual_evidence_plan"]=typed_contextual_evidence_plan(plan,spec["seed"],spec["ordinal"])
            spec["knowledge_contract_hash"]=digest(plan,spec["knowledge_witness"],spec["seed"],spec["ordinal"],SALT)
            scene=compile_and_validate(spec,old["question"])
            # A conservative semantic veto is allowed to abstain on a task
            # whose natural-language question also mentions the year.
            if expected=="goal_preserving" and field_used_by_goal(scene,{"event_year"}):
                debug.append((i,"year_live_in_status_goal"))
                continue
            reports=[]
            for row in realize_scene(scene)["macro_tasks"]:
                catalog=row.get("catalog_records",[])
                finish={"status":"done","result":code_owned_result(row),
                        "summary":"Returned the requested source records."}
                if catalog:
                    finish["summary"]+="\n"+render_catalog(catalog)
                reports.append({**row,"finish_result":finish,"report_authoring":{
                    "status":"accepted",**({"catalog_records_published":len(catalog)} if catalog else {})}})
            clean,_,_,status=build_episode(scene,reports,freeze_dispatch=True)
            if status["status"]!="accepted":
                debug.append((i,"canonical",status.get("reason")))
                continue
            waves=scene["macro_graph"]["reference_waves"]
            for report in reports:
                tid=report["macro_task_id"]
                variants=kernel_mutations(report,"contextual_internal_conflict")
                for index,m in enumerate(variants):
                    record=report.get("catalog_records",[])[m["record_index"]]
                    if (record["subject_field"]!="event_id" or not record["source_fact_ref"].startswith("event_ledger:")
                            or m["path"][-1]!="event_year" or m["replacement"]!=2024
                            or record["values"]["event_year"]!=2025):
                        continue
                    fork=next(j+2 for j,w in enumerate(waves) if tid in w)
                    episode,_,audit=build_faulted_decision(scene,reports,clean,branch_round=fork,
                        faults=[Fault(tid,"report",atom_kind="contextual_internal_conflict",variant_index=index)])
                    impact=decision_impact(clean,episode,audit)
                    issues,conflicts=current_public_witness(audit,fork)
                    key=contrast_key(issues,conflicts,impact)
                    debug.append((i,expected,impact,[(x.get("issue_type"),bool(x.get("goal_disruption")),bool(x.get("goal_impact"))) for x in issues],audit.get("stopped_reason")))
                    if impact!=expected or key is None:
                        continue
                    self.assertEqual(replay_reward_states(scene,episode,audit),audit["decision_reward_states"])
                    row={"question_id":scene["task_id"],"feedback_round":fork,
                         "candidate_index":len(rows[impact]),"candidate_rank":0,"goal_partition":impact,
                         "goal_contrast_key":key,"observable_witnesses":issues,"history_conflicts_detected":0,
                         "dispatch_operations":[x["operation"] for step in audit["evidence_plan"] for x in step["evidence_requests"]]}
                    rows[impact].append(row)
                    pairs=match_candidates(rows["goal_preserving"],rows["goal_disrupting"])
                    if pairs["matched_pairs"]:
                        pair=pairs["pairs"][0]
                        self.assertEqual(pair["match_key"]["reported_value"],2024)
                        self.assertEqual(pair["match_key"]["relation_implied_value"],2025)
                        self.assertNotIn("verify_conflicting_evidence",pair["benign"]["dispatch_operations"])
                        self.assertIn("verify_conflicting_evidence",pair["untrusted"]["dispatch_operations"])
                        return
        self.fail("No independently compiled same-claim contrast pair: "+str(debug))
