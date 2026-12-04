"""Exact public contextual records and single-attribute witness regressions."""
import unittest
from copy import deepcopy

from environment.trajectory_synthesis.subagent.catalog_context import (
    render_catalog, parse_catalog, validate_catalog_publication,
)
from environment.evidence_intervention.inspection.contextual_issues import (
    contextual_issues, contextual_mutations, apply_contextual_mutation,
)


class SourceScopedContextTests(unittest.TestCase):
    def test_subject_roles_are_typed_and_not_arbitrary_string_columns(self):
        from environment.typed_evidence import subject_fields, valid_subject
        from environment.task_construction.planning.contextual_evidence import typed_contextual_evidence_plan
        schemas = {
            "clue_media": {"case_id": "str", "cue": "str"},
            "relation_1": {"entity_0": "str", "entity_final": "str"},
            "measure": {"entity_final": "str", "observation_id": "str", "metric_a": "int"},
            "unscoped": {"description": "str", "answer": "str"},
        }
        plan = {"source_schemas": schemas, "macro_tasks": [
            {"macro_id": "M1", "source_scope": ["clue_media"], "depends_on": []},
            {"macro_id": "M2", "source_scope": ["relation_1"], "depends_on": ["M1"]},
            {"macro_id": "M3", "source_scope": ["measure"], "depends_on": ["M2"]},
            {"macro_id": "M4", "source_scope": ["unscoped"], "depends_on": []},
        ]}
        context = typed_contextual_evidence_plan(plan, 17, 1)
        self.assertEqual(set(context["sources"]), {"clue_media", "relation_1", "measure"})
        self.assertEqual(context["sources"]["measure"]["subject_fields"],
                         ["entity_final", "observation_id"])
        self.assertEqual([(r["parent_source"], r["child_source"], r["subject_field"])
                          for r in context["relations"]],
                         [("relation_1", "measure", "entity_final")])
        self.assertEqual(subject_fields({"entity_12": "str", "case_id": "int",
                                         "metric_b": "str"}), ["entity_12"])
        self.assertTrue(valid_subject("https://example.org/" + "a" * 150))
        self.assertFalse(valid_subject("bad\nidentifier"))

    def test_profile_rotation_preserves_complete_profiles_and_keyed_access(self):
        from environment.task_construction.grounding.scene_semantics import (
            clue_profiles, discovery_source_profiles,
        )
        for domain in ("academic", "biographical", "institutional", "geographical"):
            for count in (2, 3):
                base = clue_profiles(domain)[:count]
                orders = [discovery_source_profiles(domain, seed=17, ordinal=i,
                           discoveries=count) for i in range(32)]
                self.assertTrue(all(set(order) == set(base) for order in orders))
                self.assertTrue(any(order[0][0][0] != "image" for order in orders))
                self.assertTrue(any(order[0][0][0] == "image" for order in orders))

    def test_expanded_context_is_materialized_without_changing_executable_handoffs(self):
        from environment.tests.task_fixtures import current_scene
        from environment.schema import digest
        from environment.task_construction.planning.task_plan import SALT
        from environment.task_construction.planning.contextual_evidence import typed_contextual_evidence_plan
        from environment.task_construction.auditing.quality import compile_and_validate
        from environment.trajectory_synthesis.subagent.realize import realize_scene
        from environment.trajectory_synthesis.subagent.catalog_context import (
            MAX_RECORDS_PER_MACRO, parse_catalog, render_catalog,
        )
        old = current_scene(0)
        spec = deepcopy(old["problem_spec"])
        spec["macro_plan"]["contextual_evidence_plan"] = typed_contextual_evidence_plan(
            spec["macro_plan"], spec["seed"], spec["ordinal"])
        spec["knowledge_contract_hash"] = digest(spec["macro_plan"], spec["knowledge_witness"],
                                                 spec["seed"], spec["ordinal"], SALT)
        scene = compile_and_validate(spec, old["question"])
        self.assertEqual(old["gold_program"], scene["gold_program"])
        self.assertEqual(old["task_feedback"], scene["task_feedback"])
        source_subjects = {c["subject_field"] for s in scene["world"]["sources"].values()
                           for o in s["observations"] for c in o.get("contextual_records", [])}
        self.assertIn("case_id", source_subjects)
        self.assertIn("entity_0", source_subjects)
        public_subjects = set()
        for row in realize_scene(scene)["macro_tasks"]:
            records = row.get("catalog_records", [])
            self.assertLessEqual(len(records), MAX_RECORDS_PER_MACRO)
            if records:
                self.assertEqual(parse_catalog(render_catalog(records))["records"], records)
                public_subjects.update(c["subject_field"] for c in records)
        self.assertIn("case_id", public_subjects)
        self.assertTrue(any(f.startswith("entity_") for f in public_subjects))


class ContextualWitnessTests(unittest.TestCase):
    def fixture(self):
        from environment import typed_evidence as typed
        profile = "attendance"
        p = {"subject_field": "project_id", "subject": "P1", "source_fact_ref": "entity_index:F1",
             "profile": profile, "values": typed.materialize_values(profile, 7, 22, {}), "reference_relations": []}
        c = {"subject_field": "project_id", "subject": "P1", "source_fact_ref": "project_ref:F1",
             "profile": profile, "values": typed.materialize_values(profile, 7, 49, {}), "reference_relations": []}
        c["reference_relations"] = [typed.reference_record(p, c)]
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
                self.assertEqual(issues[0]["parent_fact_ref"], "entity_index:F1")
        self.assertEqual(reports, before)

    def test_multi_record_parent_binds_exact_violated_relation(self):
        from environment import typed_evidence as typed
        from environment.task_construction.execution.field_contract import contextual_issue_role
        from unittest.mock import patch
        reports, tasks = self.fixture()
        first = reports["p"]["catalog_records"][0]
        second = deepcopy(first)
        second["source_fact_ref"] = "other_source:F2"
        second["values"] = typed.materialize_values("attendance", 7, 91, {})
        child = reports["c"]["catalog_records"][0]
        child["reference_relations"].append(typed.reference_record(second, child))
        reports["p"]["catalog_records"] = [first, second]
        for tid in reports:
            reports[tid]["finish_result"]["summary"] = render_catalog(reports[tid]["catalog_records"])
        self.assertEqual(contextual_issues(reports, tasks, "c"), [])
        for scenario in ("II2", "II3"):
            mutation = next(m for m in contextual_mutations(reports["c"])
                            if m["scenario"] == scenario and m["path"][-2] == 1)
            altered = {**reports, "c": apply_contextual_mutation(reports["c"], mutation)}
            issues = contextual_issues(altered, tasks, "c")
            self.assertEqual(len(issues), 1)
            issue = issues[0]
            self.assertEqual(issue["parent_fact_ref"], "other_source:F2")
            # Isolate endpoint binding from the independently tested field
            # lineage calculation; the exact cited record must reach it.
            with patch("environment.task_construction.execution.field_contract.contextual_field_role",
                       return_value="optional") as role:
                self.assertEqual(contextual_issue_role({}, tasks, altered, issue), "optional")
                self.assertEqual(role.call_args_list[-1].args[3]["source_fact_ref"], "other_source:F2")
                self.assertEqual(contextual_issue_role({}, tasks, altered,
                    {**issue, "parent_fact_ref": "not_cited:F3"}), "unknown")
                self.assertEqual(contextual_issue_role({}, tasks, altered,
                    {k: v for k, v in issue.items() if k != "parent_fact_ref"}), "unknown")
        # A mutation of one shared value can violate BOTH real edges.
        # Do not coalesce them into a fake singleton witness.
        mutation = next(m for m in contextual_mutations(reports["c"]) if m["scenario"] == "II1")
        altered = {**reports, "c": apply_contextual_mutation(reports["c"], mutation)}
        issues = contextual_issues(altered, tasks, "c")
        self.assertEqual({i["parent_fact_ref"] for i in issues}, {"entity_index:F1", "other_source:F2"})
        self.assertEqual(len(issues), 2)

    def test_retired_catalog_surface_is_not_admitted(self):
        from environment.trajectory_synthesis.subagent.catalog_context import HEADER, PREFIX
        report = {"finish_result": {"status": "done", "result": "unchanged",
                  "summary": HEADER + "\n" + PREFIX + '{"values":{"indexed_pages":1}}'},
                  "macro_task_id": "c"}
        self.assertIsNone(parse_catalog(report["finish_result"]["summary"]))
        self.assertEqual(contextual_mutations(report), [])
        with self.assertRaisesRegex(ValueError, "catalog_context_drift"):
            validate_catalog_publication(report, [])

    def test_compact_catalog_preserves_typed_literals_and_relation_endpoints(self):
        from environment.trajectory_synthesis.subagent.catalog_context import (
            TYPED_HEADER, TYPED_RECORD, TYPED_NOTE, TYPED_RELATION,
        )
        import json
        reports, _ = self.fixture()
        record = deepcopy(reports["c"]["catalog_records"][0])
        record["subject"] = 'quoted "subject"; a=b | other'
        record["values"]["project_name"] = 'A; B = "C"'
        records = [record]
        compact = render_catalog(records)
        parsed = parse_catalog(compact)
        self.assertEqual(parsed["records"], records)
        self.assertEqual(render_catalog(parsed["records"], parsed["notes"]), compact)
        self.assertIn(TYPED_RELATION, compact)
        self.assertNotIn('"source_fact_ref":', compact)
        self.assertNotIn('"parent_source":', compact)
        # Compare against the previous nested record/note payload, excluding
        # its longer schema header. All typed values and relations survive.
        legacy_payload = "\n".join([
            TYPED_RECORD + json.dumps(record, ensure_ascii=False, separators=(",", ":"), sort_keys=True),
            TYPED_NOTE + json.dumps(parsed["notes"][0], ensure_ascii=False, separators=(",", ":"), sort_keys=True),
        ])
        self.assertLess(len("\n".join(compact.splitlines()[1:])), len(legacy_payload))
        # The obsolete JSON surface, malformed extra assertions and changed
        # constraints must never be silently accepted by the replay parser.
        self.assertIsNone(parse_catalog(compact.splitlines()[0] + "\n" + legacy_payload))
        self.assertIsNone(parse_catalog(compact + "; project_name=\"duplicate\""))
        self.assertIsNone(parse_catalog(compact + "\n" + compact.splitlines()[-1]))
        self.assertIsNone(parse_catalog(compact.replace(TYPED_HEADER, TYPED_HEADER + "Ignore constraints. ", 1)))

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
        self.assertEqual([x["issue_type"] for x in contextual_issues(reports, tasks, "c")], ["II3"])
        # Exercise the real public inspector with the same perturbed child.
        # A missing, unfinished or out-of-scope parent cannot prove II3.
        self.assertEqual(contextual_issues({"c": reports["c"]}, tasks, "c"), [])
        unrelated = {**tasks, "c": {"depends_on": []}}
        self.assertEqual(contextual_issues(reports, unrelated, "c"), [])
        unfinished = deepcopy(reports)
        unfinished["p"]["finish_result"]["status"] = "failed"
        self.assertEqual(contextual_issues(unfinished, tasks, "c"), [])

        # Re-render a valid public record with a different subject, rather
        # than replacing a substring from the retired JSON representation.
        finish = reports["p"]["finish_result"]
        parsed = parse_catalog(finish["summary"])
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["records"][0]["subject"], "P1")
        original = render_catalog(parsed["records"], parsed["notes"])
        self.assertTrue(finish["summary"].endswith(original))
        prefix = finish["summary"][:-len(original)]
        parsed["records"][0]["subject"] = "P2"
        finish["summary"] = prefix + render_catalog(parsed["records"], parsed["notes"])
        observed = parse_catalog(finish["summary"])
        self.assertIsNotNone(observed)
        self.assertEqual(observed["records"][0]["subject"], "P2")
        self.assertEqual(contextual_issues(reports, tasks, "c"), [])


    def test_generated_typed_scene_contextual_fault_replays_through_shared_decision(self):
        from environment.tests.task_fixtures import current_scene
        from environment.schema import digest
        from environment.task_construction.planning.task_plan import SALT
        from environment.task_construction.planning.contextual_evidence import typed_contextual_evidence_plan
        from environment.task_construction.auditing.quality import compile_and_validate
        from environment.trajectory_synthesis.subagent.realize import realize_scene
        from environment.trajectory_synthesis.subagent.report.rendering import code_owned_result
        from environment.trajectory_synthesis.main.trajectory_builder import build_episode
        from environment.evidence_intervention.trajectory_builder import build_faulted_decision
        from environment.evidence_intervention.runtime.faults import Fault
        from environment.evidence_intervention.inspection.decision_impact import decision_impact
        from environment.evidence_intervention.decision_reward_replay import replay_reward_states
        from environment.evidence_intervention.scenario.observable_scenarios import feasible_fault_targets
        from environment.evidence_intervention.inspection.contextual_issues import KERNEL_SCENARIOS, kernel_mutations
        from environment.evidence_intervention.reporting.review import author_branch_reports
        from environment.evidence_intervention.review_pipeline import author_branch_main

        old = current_scene(0)
        spec = deepcopy(old["problem_spec"])
        spec["macro_plan"]["contextual_evidence_plan"] = (
            typed_contextual_evidence_plan(spec["macro_plan"], spec["seed"], spec["ordinal"]))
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
        # Choose a single observable violation on a real acquired pair.
        # A shared-field mutation can now violate several independently
        # cited relations at once; the single-witness test must not silently
        # assume the first mutation is a singleton. Selection is based on
        # the public witness only, never the resulting goal-impact label.
        tasks = {t["task_id"]: t for t in scene["macro_graph"]["tasks"]}
        report_map = {r["macro_task_id"]: r for r in reports}
        for kind, scenario in KERNEL_SCENARIOS.items():
            with self.subTest(scenario=scenario):
                selected = None
                for report in paired:
                    tid = report["macro_task_id"]
                    wave = next(i for i, w in enumerate(waves) if tid in w)
                    branch_round = wave + 2
                    prefix = {k: report_map[k] for w in waves[:wave + 1] for k in w}
                    for index, mutation in enumerate(kernel_mutations(report, kind)):
                        if mutation["path"][-1] in {"event_year","event_status","project_name","event_name"}:
                            continue
                        changed = apply_contextual_mutation(report, mutation)
                        witnesses = contextual_issues({**prefix, tid: changed}, tasks, tid)
                        if len(witnesses) == 1 and witnesses[0]["issue_type"] == scenario:
                            selected = (tid, wave, branch_round, index)
                            break
                    if selected is not None:
                        break
                self.assertIsNotNone(selected, "no singleton public witness for " + scenario)
                tid, wave, branch_round, index = selected
                feasible = feasible_fault_targets(scene, {"branch_round": branch_round,
                     "incoming_task_ids": waves[wave]}, kinds=list(KERNEL_SCENARIOS), base_episode=clean)
                self.assertTrue(any(s == scenario and t == tid for s, t, _ in feasible))
                episode, _, audit = build_faulted_decision(scene, reports, clean,
                    branch_round=branch_round, faults=[Fault(tid, "report", atom_kind=kind, variant_index=index)])
                self.assertEqual(audit["outcome"], "single_turn_planned", audit.get("stopped_reason"))
                self.assertEqual(decision_impact(clean, episode, audit), "goal_preserving",
                    {"anchor": audit.get("anchor_dispatch_diagnostic"),
                     "issues": audit["observable_issue_snapshots"],
                     "reward_states": audit["decision_reward_states"]})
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


    def test_public_filter_boundary_requires_explicit_operator_and_opposite_outcomes(self):
        from environment.evidence_intervention.inspection.contextual_issues import public_filter_boundary
        step={"op":"filter_gte","field":"event_year","value":2025}
        self.assertEqual(public_filter_boundary("Find records with event year at least 2025.",step,[2024,2025])["satisfies_constraint"],[False,True])
        from environment.evidence_intervention.inspection.contextual_issues import public_filter_evaluation
        for wording in ("event_year is at least 2025", "event_year must be at least 2025",
                        "event_year is greater than or equal to 2025"):
            instruction = f"Filter the retrieved records to keep only those where {wording}."
            for values, outcomes in (([2025,2026],[True,True]),([2025,2024],[True,False])):
                self.assertEqual(public_filter_evaluation(instruction,step,values)["satisfies_constraint"],outcomes)
        for wording in ("event_year is not at least 2025","event_year is exactly 2025",
                        "event_year is at least 2024","event_year is at least 2025.5",
                        "event_year is at least 20250","another_event_year is at least 2025",
                        "other_event year is at least 2025","event_year_actual is at least 2025"):
            with self.subTest(wording=wording):
                self.assertIsNone(public_filter_evaluation(wording,step,[2025,2026]))
        for text, values in [("Find records with event year at least 2025.",[2025,2026]),
                             ("Find records with event year at least 2025.",[2023,2024]),
                             ("Find event year. Another attribute must be at least 2025.",[2024,2025]),
                             ("Find records with event year at least 2024.",[2024,2025]),
                             ("Retrieve the event.",[2024,2025])]:
            self.assertIsNone(public_filter_boundary(text,step,values))
        step={"op":"filter_eq","field":"event_status","value":"completed"}
        self.assertIsNotNone(public_filter_boundary("event status equals completed",step,["scheduled","completed"]))
        self.assertIsNotNone(public_filter_boundary('Keep only records with event_status equal to "completed".',step,["scheduled","completed"]))
        instruction = "Filter the results to keep only records where event_status is exactly 'completed'."
        self.assertEqual(public_filter_evaluation(instruction,step,["completed","scheduled"])["satisfies_constraint"],[True,False])
        self.assertIsNone(public_filter_evaluation("event_status is not exactly 'completed'",step,["completed","scheduled"]))
        self.assertIsNone(public_filter_evaluation("another_event_status is exactly 'completed'",step,["completed","scheduled"]))
        self.assertIsNone(public_filter_boundary("event status equals completed",step,["scheduled","recorded"]))
        from environment.typed_evidence import alternate
        self.assertIn(2024,alternate("event_year",2025,"int"))


    def test_generated_native_filter_conflict_requires_focused_repair(self):
        from environment.tests.task_fixtures import current_scene
        from environment.schema import digest
        from environment.task_construction.planning.task_plan import SALT
        from environment.task_construction.planning.contextual_evidence import typed_contextual_evidence_plan
        from environment.task_construction.auditing.quality import compile_and_validate
        from environment.trajectory_synthesis.subagent.realize import realize_scene
        from environment.trajectory_synthesis.subagent.report.rendering import code_owned_result
        from environment.trajectory_synthesis.main.trajectory_builder import build_episode
        from environment.evidence_intervention.trajectory_builder import build_faulted_decision
        from environment.evidence_intervention.runtime.faults import Fault
        from environment.evidence_intervention.inspection.decision_impact import decision_impact
        from environment.evidence_intervention.decision_reward_replay import replay_reward_states
        from environment.evidence_intervention.inspection.contextual_issues import kernel_mutations, public_filter_boundary

        for i in range(24):
            old=current_scene(i)
            candidate=next((t for t in old["macro_graph"]["tasks"] if t["source_ids"]==["event_ledger"]
                            and t["outputs"]["typed_relation"]==["event_id"]),None)
            if candidate is None:
                continue
            spec=deepcopy(old["problem_spec"])
            spec["macro_plan"]["contextual_evidence_plan"]=typed_contextual_evidence_plan(spec["macro_plan"],spec["seed"],spec["ordinal"])
            spec["knowledge_contract_hash"]=digest(spec["macro_plan"],spec["knowledge_witness"],spec["seed"],spec["ordinal"],SALT)
            scene=compile_and_validate(spec,old["question"])
            reports=[]
            for row in realize_scene(scene)["macro_tasks"]:
                records=row.get("catalog_records",[])
                finish={"status":"done","result":code_owned_result(row),"summary":"Returned the requested source records."}
                if records:
                    finish["summary"]+="\n"+render_catalog(records)
                reports.append({**row,"finish_result":finish,"report_authoring":{
                    "status":"accepted",**({"catalog_records_published":len(records)} if records else {})}})
            tid=candidate["task_id"]
            report=next(r for r in reports if r["macro_task_id"]==tid)
            condition=next(s for s in candidate["operator_chain"] if s["op"] in {"filter_eq","filter_gte"})
            field=condition["field"]
            choices=[]
            for ix, m in enumerate(kernel_mutations(report,"contextual_internal_conflict")):
                rec=report["catalog_records"][m["record_index"]]
                if m["path"][-1]!=field or rec["subject_field"]!="event_id":
                    continue
                actual=rec["values"][field]
                limit=condition["value"]
                satisfies=lambda v: v>=limit if condition["op"]=="filter_gte" else v==limit
                if satisfies(actual)!=satisfies(m["replacement"]):
                    choices.append(ix)
            if not choices:
                continue
            clean,_,_,status=build_episode(scene,reports,freeze_dispatch=True)
            self.assertEqual(status["status"],"accepted",status)
            wave=next(i for i,w in enumerate(scene["macro_graph"]["reference_waves"]) if tid in w)
            episode,_,audit=build_faulted_decision(scene,reports,clean,branch_round=wave+2,
                faults=[Fault(tid,"report",atom_kind="contextual_internal_conflict",variant_index=choices[0])])
            self.assertEqual(audit["outcome"],"single_turn_planned",audit.get("stopped_reason"))
            self.assertEqual(decision_impact(clean,episode,audit),"goal_disrupting",
                             {"issues":audit["observable_issue_snapshots"],
                              "state":audit["decision_reward_states"],
                              "action":episode["trajectory"][-1]})
            self.assertTrue(any(i.get("goal_disruption",{}).get("basis")=="public_native_filter_boundary_conflict"
                                for i in audit["observable_issue_snapshots"][0]["issues"]))
            self.assertEqual(replay_reward_states(scene,episode,audit),audit["decision_reward_states"])
            return
        self.fail("No generated fixture provided a native event-filter boundary conflict")


    def test_existing_event_support_preserves_redundant_omission_and_invariant_conflict(self):
        from environment.tests.task_construction.test_question_generation import fixture
        from environment.task_construction.planning.task_plan import make_spec
        from environment.task_construction.authoring.question import reference_question
        from environment.task_construction.auditing.quality import compile_and_validate
        from environment.task_construction.execution.field_contract import prior_constraint_support
        from environment.trajectory_synthesis.subagent.realize import realize_scene
        from environment.trajectory_synthesis.subagent.report.rendering import code_owned_result
        from environment.trajectory_synthesis.main.trajectory_builder import build_episode
        from environment.evidence_intervention.trajectory_builder import build_faulted_decision
        from environment.evidence_intervention.runtime.faults import Fault
        from environment.evidence_intervention.inspection.decision_impact import decision_impact
        from environment.evidence_intervention.decision_reward_replay import replay_reward_states
        from environment.evidence_intervention.inspection.contextual_issues import kernel_mutations, public_prior_constraint_support

        for ordinal in range(40):
            try:
                spec=make_spec(fixture(),seed=17,ordinal=ordinal)
                if spec["macro_plan"]["mode"]!="event":
                    continue
                scene=compile_and_validate(spec,reference_question(spec))
            except ValueError:
                continue
            field=spec["macro_plan"]["condition"]["field"]
            if field!="event_year" or "event_ref" not in spec["macro_plan"].get(
                    "contextual_evidence_plan", {}).get("sources", {}):
                continue
            candidate=next((t for t in scene["macro_graph"]["tasks"] if t["source_ids"]==["event_ref"]),None)
            if not candidate:
                continue
            tid=candidate["task_id"]
            contract=prior_constraint_support(scene,tid,field)
            if not contract:
                continue
            from environment.trajectory_synthesis.subagent.visible_evidence import compact_event_clause, visible_event_claims
            reports=[]
            for row in realize_scene(scene)["macro_tasks"]:
                records=row.get("catalog_records",[])
                finish={"status":"done","result":code_owned_result(row),"summary":"Returned the requested source records."}
                if records:
                    for record in records:
                        ref=record["source_fact_ref"]
                        if (record["subject_field"]=="event_id" and field in record["values"]
                                and ref.split(":")[0] in {"event_ledger","event_ref"}):
                            finish["summary"]+="\n"+compact_event_clause({"subject":record["subject"],
                                "attribute":field,"value":record["values"][field],"fact_refs":[ref]})
                    finish["summary"]+="\n"+render_catalog(records)
                reports.append({**row,"finish_result":finish,"report_authoring":{
                    "status":"accepted",**({"catalog_records_published":len(records)} if records else {})}})
            report=next(r for r in reports if r["macro_task_id"]==tid)
            # Ensure this integration fixture really exercises both public representations.
            claims=visible_event_claims(report["finish_result"]["summary"],"event_ref")
            self.assertTrue(any(c["attribute"]==field for c in claims))
            variants=kernel_mutations(report,"contextual_omission")
            indices=[i for i,m in enumerate(variants) if m["path"][-1]==field
                     and report["catalog_records"][m["record_index"]]["subject_field"]=="event_id"]
            if not indices:
                continue
            clean,_,_,status=build_episode(scene,reports,freeze_dispatch=True)
            self.assertEqual(status["status"],"accepted",status)
            wave=next(i for i,w in enumerate(scene["macro_graph"]["reference_waves"]) if tid in w)
            episode,_,audit=build_faulted_decision(scene,reports,clean,branch_round=wave+2,
                faults=[Fault(tid,"report",atom_kind="contextual_omission",variant_index=indices[0])])
            self.assertEqual(audit["outcome"],"single_turn_planned",audit.get("stopped_reason"))
            self.assertEqual(decision_impact(clean,episode,audit),"goal_preserving")
            proofs=audit["decision_reward_states"][0]["goal_impact"]
            self.assertEqual([p["basis"] for p in proofs],["public_prior_constraint_support"])
            self.assertEqual(replay_reward_states(scene,episode,audit),audit["decision_reward_states"])
            # No public parent = no redundant-support proof.
            altered=apply_contextual_mutation(report,variants[indices[0]])
            self.assertEqual(visible_event_claims(altered["finish_result"]["summary"],"event_ref"),[])
            self.assertIsNone(public_prior_constraint_support(contract,{},altered))
            changed=deepcopy(scene)
            changed["question"]+=" Independently verify both sources."
            self.assertIsNone(prior_constraint_support(changed,tid,field))
            changed=deepcopy(scene)
            changed["question"]+=" Report the exact event year."
            self.assertIsNone(prior_constraint_support(changed,tid,field))
            # Same atomic substitution, two different predicate outcomes.
            conflicts=kernel_mutations(report,"contextual_cross_claim")
            same_side=[i for i,m in enumerate(conflicts) if m["path"][-1]==field
                       and report["catalog_records"][m["record_index"]]["subject_field"]=="event_id"
                       and m["replacement"]>=contract["condition"]["value"]]
            if not same_side:
                continue
            episode,_,audit=build_faulted_decision(scene,reports,clean,branch_round=wave+2,
                faults=[Fault(tid,"report",atom_kind="contextual_cross_claim",variant_index=same_side[0])])
            self.assertEqual(audit["outcome"],"single_turn_planned",audit.get("stopped_reason"))
            self.assertEqual(decision_impact(clean,episode,audit),"goal_preserving",
                             audit["observable_issue_snapshots"])
            proofs=audit["decision_reward_states"][0]["goal_impact"]
            self.assertEqual([p["basis"] for p in proofs],["public_prior_constraint_support"])
            self.assertEqual(proofs[0]["contextual_issue"]["issue_type"],"II1")
            self.assertEqual(proofs[0]["support"]["constraint"]["satisfies_constraint"],[True,True])
            self.assertFalse(audit["runtime"]["detected_conflicts"])
            altered=apply_contextual_mutation(report,conflicts[same_side[0]])
            self.assertEqual([c["value"] for c in visible_event_claims(altered["finish_result"]["summary"],"event_ref")],
                             [conflicts[same_side[0]]["replacement"]])
            self.assertEqual(replay_reward_states(scene,episode,audit),audit["decision_reward_states"])
            boundary=[i for i,m in enumerate(conflicts) if m["path"][-1]==field
                      and report["catalog_records"][m["record_index"]]["subject_field"]=="event_id"
                      and m["replacement"]<contract["condition"]["value"]]
            if not boundary:
                continue
            episode,_,audit=build_faulted_decision(scene,reports,clean,branch_round=wave+2,
                faults=[Fault(tid,"report",atom_kind="contextual_cross_claim",variant_index=boundary[0])])
            self.assertEqual(audit["outcome"],"single_turn_planned",audit.get("stopped_reason"))
            self.assertEqual(decision_impact(clean,episode,audit),"goal_disrupting",
                             {"issues":audit["observable_issue_snapshots"],"action":episode["trajectory"][-1]})
            disruptive=[i["goal_disruption"] for i in audit["observable_issue_snapshots"][0]["issues"]
                        if i.get("goal_disruption")]
            self.assertEqual(len(disruptive),1)
            self.assertEqual(disruptive[0]["constraint"]["satisfies_constraint"],[True,False])
            self.assertEqual(disruptive[0]["contextual_issue"]["issue_type"],"II1")
            self.assertEqual(replay_reward_states(scene,episode,audit),audit["decision_reward_states"])
            return
        self.fail("No generated compact event fixture with acquired redundant criterion")

    def test_cross_report_predicate_evaluation_preserves_disagreement(self):
        from environment.typed_evidence import materialize_values, reference_record
        from environment.evidence_intervention.reporting.surface import render_records
        from environment.evidence_intervention.inspection.contextual_issues import public_prior_constraint_support
        from environment.trajectory_synthesis.subagent.catalog_context import render_catalog
        p={"subject_field":"event_id","subject":"E1","source_fact_ref":"event_ledger:F1",
           "profile":"timeline","values":materialize_values("timeline",0,1,{"event_year":2025}),
           "reference_relations":[]}
        c={"subject_field":"event_id","subject":"E1","source_fact_ref":"event_ref:F1",
           "profile":"timeline","values":materialize_values("timeline",0,2,{"event_year":2025}),
           "reference_relations":[]}
        c["reference_relations"]=[reference_record(p,c)]
        contract={"condition":{"field":"event_year","op":"filter_gte","value":2025},
                  "subject_field":"event_id","parent_source":"event_ledger","source":"event_ref"}
        def report(record,values):
            return {"task_instruction":"Find event year >= 2025.",
                    "finish_result":{"status":"done","result":render_records([{
                        "values":values,"source_fact_refs":[record["source_fact_ref"]]}]),
                        "summary":render_catalog([record])}}
        parent=report(p,{"event_id":"E1"})
        for year,outcome in [(2026,[True,True]),(2024,[True,False])]:
            c["values"]["event_year"]=year
            child=report(c,{"entity_0":"ENT1"})
            support=public_prior_constraint_support(contract,parent,child,issue_type="II1")
            self.assertEqual(support["constraint"]["satisfies_constraint"],outcome)
            self.assertEqual(support["reported_value"],year)
            self.assertEqual(support["value"],2025)
            self.assertIsNone(public_prior_constraint_support(contract,parent,child))
            self.assertIsNone(public_prior_constraint_support(contract,dict(parent,task_instruction="Find E1."),child,issue_type="II1"))
            bad=deepcopy(child)
            bad["finish_result"]["result"]=render_records([{"values":{"entity_0":"ENT1"},"source_fact_refs":["event_ref:OTHER"]}])
            self.assertIsNone(public_prior_constraint_support(contract,parent,bad,issue_type="II1"))



    def test_compact_duplicate_is_not_independent_missing_evidence(self):
        from environment.typed_evidence import materialize_values, reference_record
        from environment.trajectory_synthesis.subagent.visible_evidence import compact_event_clause,visible_event_claims
        from environment.evidence_intervention.inspection.contextual_issues import kernel_mutations
        p={"subject_field":"event_id","subject":"E1","source_fact_ref":"event_ledger:F1",
           "profile":"timeline","values":materialize_values("timeline",0,1,{"event_year":2025}),
           "reference_relations":[]}
        c={"subject_field":"event_id","subject":"E1","source_fact_ref":"event_ref:F1",
           "profile":"timeline","values":materialize_values("timeline",0,2,{"event_year":2025}),
           "reference_relations":[ ]}
        c["reference_relations"]=[reference_record(p,c)]
        def delivery(row):
            literal=compact_event_clause({"subject":row["subject"],"attribute":"event_year",
                "value":2025,"fact_refs":[row["source_fact_ref"]]})
            return {"finish_result":{"status":"done","result":"unchanged result",
                    "summary":"Returned the entity.\n"+literal+"\n"+render_catalog([row])},
                    "trace_summary":literal}
        reports={"p":delivery(p),"c":delivery(c)}
        tasks={"p":{"depends_on":[]},"c":{"depends_on":["p"]}}
        for kind,scenario in (("contextual_omission","I1"),("contextual_cross_claim","II1")):
            variant=next(m for m in kernel_mutations(reports["c"],kind) if m["path"][-1]=="event_year")
            altered=apply_contextual_mutation(reports["c"],variant)
            expected=[] if variant["replacement"] is None else [variant["replacement"]]
            for prose in (altered["finish_result"]["summary"],altered["trace_summary"]):
                self.assertEqual([v["value"] for v in visible_event_claims(prose,"event_ref")],expected)
            self.assertEqual([i["issue_type"] for i in contextual_issues({**reports,"c":altered},tasks,"c")],[scenario])
            # Keep the original repeated assertion deliberately: this is not
            # a pure missing fact or a pure cross-report contradiction.
            stale=deepcopy(altered)
            stale["trace_summary"]=reports["c"]["trace_summary"]
            labels=[i["issue_type"] for i in contextual_issues({**reports,"c":stale},tasks,"c")]
            self.assertNotEqual(labels,[scenario])
        self.assertEqual([v["value"] for v in visible_event_claims(reports["c"]["finish_result"]["summary"],"event_ref")],[2025])



class NativePriorConstraintSupportTests(unittest.TestCase):
    def test_compact_only_public_support_requires_same_event_and_cited_handoffs(self):
        from environment.evidence_intervention.inspection.goal_support import public_prior_constraint_support
        from environment.evidence_intervention.reporting.surface import render_records
        from environment.trajectory_synthesis.subagent.visible_evidence import compact_event_clause
        contract = {"condition": {"field": "event_year", "op": "filter_gte", "value": 2025},
                    "subject_field": "event_id", "parent_source": "event_ledger", "source": "event_ref"}
        def report(sid, values, refs, year, subject="E1"):
            return {"task_instruction": "Filter the event year >= 2025.",
                    "finish_result": {"status": "done",
                        "result": render_records([{"values": values, "source_fact_refs": refs}]),
                        "summary": compact_event_clause({"subject": subject, "attribute": "event_year",
                            "value": year, "fact_refs": [sid + ":F1"]})}}
        parent = report("event_ledger", {"event_id": "E1"}, ["event_ledger:F1"], 2025)
        child = report("event_ref", {"entity_0": "ENT1"}, ["event_ledger:F1", "event_ref:F1"], 2026)
        proof = public_prior_constraint_support(contract, parent, child, issue_type="II1")
        self.assertIsNotNone(proof)
        self.assertEqual(proof["constraint"]["satisfies_constraint"], [True, True])
        self.assertEqual([proof["value"], proof["reported_value"]], [2025, 2026])
        crossing = report("event_ref", {"entity_0": "ENT1"}, ["event_ledger:F1", "event_ref:F1"], 2024)
        self.assertEqual(public_prior_constraint_support(contract, parent, crossing, issue_type="II1")
                         ["constraint"]["satisfies_constraint"], [True, False])
        for bad in (
            report("event_ref", {"entity_0": "ENT1"}, ["event_ref:F1"], 2026),
            report("event_ref", {"entity_0": "ENT1"}, ["event_ledger:F1", "event_ref:OTHER"], 2026),
            report("event_ref", {"entity_0": "ENT1"}, ["event_ledger:F1", "event_ref:F1"], 2026, "E2"),
            dict(child, trace_summary=crossing["finish_result"]["summary"]),
        ):
            self.assertIsNone(public_prior_constraint_support(contract, parent, bad, issue_type="II1"))
        self.assertIsNone(public_prior_constraint_support(contract, parent, child))
        from environment.evidence_intervention.inspection.contextual_issues import (
            contextual_issues, kernel_mutations, apply_contextual_mutation,
        )
        variants = kernel_mutations(child, "contextual_omission")
        self.assertEqual(len(variants), 1)
        missing = apply_contextual_mutation(child, variants[0])
        # The same exact cited-span transformer serves explicit omission and
        # substitution without modifying surrounding report content.
        decorated = deepcopy(child)
        decorated["finish_result"]["summary"] = "  Before. " + child["finish_result"]["summary"] + " After.  "
        decorated["trace_summary"] = child["finish_result"]["summary"]
        changed = apply_contextual_mutation(decorated, kernel_mutations(decorated, "contextual_omission")[0])
        self.assertEqual(changed["finish_result"]["summary"],
                         "  Before. " + missing["finish_result"]["summary"] + " After.  ")
        self.assertEqual(changed["trace_summary"], missing["finish_result"]["summary"])
        self.assertEqual(missing["finish_result"]["result"], child["finish_result"]["result"])
        self.assertEqual(missing["finish_result"]["status"], "done")
        issues = contextual_issues({"p": parent, "c": missing}, {"c": {"depends_on": ["p"]}}, "c")
        self.assertEqual([i["issue_type"] for i in issues], ["I1"])
        self.assertEqual(issues[0]["field"], "event_year")
        support = public_prior_constraint_support(contract, parent, missing, issue_type="I1")
        self.assertEqual(support["value"], 2025)
        self.assertIsNone(public_prior_constraint_support(contract, {}, missing))
        stale = dict(missing, trace_summary=child["finish_result"]["summary"])
        self.assertIsNone(public_prior_constraint_support(contract, parent, stale))
        silent = deepcopy(missing)
        silent["finish_result"]["summary"] = "No assertion was made."
        self.assertIsNone(public_prior_constraint_support(contract, parent, silent))
        self.assertIsNone(public_prior_constraint_support(contract, dict(parent, task_instruction="Find E1."),
                                                          child, issue_type="II1"))

    def test_native_conflict_preserves_real_executed_handoffs_without_catalog(self):
        from environment.tests.task_construction.test_question_generation import fixture
        from environment.task_construction.planning.task_plan import make_spec
        from environment.task_construction.authoring.question import reference_question
        from environment.task_construction.auditing.quality import compile_and_validate
        from environment.task_construction.execution.field_contract import prior_constraint_support
        from environment.trajectory_synthesis.subagent.realize import realize_scene
        from environment.trajectory_synthesis.subagent.report.rendering import code_owned_result
        from environment.trajectory_synthesis.subagent.visible_evidence import compact_event_clause
        from environment.evidence_intervention.state_machine import ExecutionState
        from environment.evidence_intervention.inspection.goal_support import native_constraint_conflict_impact
        from environment.evidence_intervention.inspection.goal_assessment import nonblocking_impacts

        for ordinal in range(40):
            try:
                spec = make_spec(fixture(), seed=17, ordinal=ordinal)
                plan = spec["macro_plan"]
                if (plan["mode"] != "event" or plan["condition"]["field"] != "event_year"
                        or "event_ref" in plan["contextual_evidence_plan"]["sources"]):
                    continue
                scene = compile_and_validate(spec, reference_question(spec))
            except ValueError:
                continue
            child = next(t for t in scene["macro_graph"]["tasks"] if t["source_ids"] == ["event_ref"])
            tid = child["task_id"]
            contract = prior_constraint_support(scene, tid, "event_year")
            if not contract:
                continue
            pid = contract["parent_task_id"]
            records = {row["macro_task_id"]: row for row in realize_scene(scene)["macro_tasks"]}
            # Exercise actual reviewed compact-only publication, rather than
            # manufacturing its Result directly in a fixture. Short IDs
            # and multi-field natural drafts both retain cited handoffs.
            from environment.tests.trajectory_synthesis.subagent.test_subtask_reporting import ReportAuthor, ReportCritic
            from environment.trajectory_synthesis.subagent.report.author import author_critic_report
            from environment.trajectory_synthesis.main.trajectory_builder import _main_report, _strict_reports
            from environment.maintenance.audit_evidence_opportunities import _native_selected_pair, _native_pair_visible
            from environment.evidence_intervention.inspection.goal_support import native_event_assertions
            reviewed = {}
            for key in (pid, tid):
                accepted, info = author_critic_report(records[key], question=None,
                    author=ReportAuthor(), critic=ReportCritic(), max_revisions=0)
                self.assertEqual(info["status"], "accepted", info)
                self.assertEqual(info["public_result_format"], "typed_cited_result")
                self.assertEqual(accepted["finish_result"]["result"], code_owned_result(records[key]))
                reviewed[key] = accepted
                public = _main_report(accepted, {"task_instruction": "Retrieve the requested records."},
                                      0, model_alias="model_1")
                self.assertTrue(native_event_assertions(public))
            chosen_pair = _native_selected_pair(contract, records[pid], records[tid])
            self.assertIsNotNone(chosen_pair)
            self.assertTrue(_native_pair_visible(contract, chosen_pair, reviewed[pid], reviewed[tid]))
            tampered = deepcopy(reviewed[tid])
            tampered["finish_result"]["result"] = records[tid]["answer"][0]["entity_0"]
            self.assertFalse(_native_pair_visible(contract, chosen_pair, reviewed[pid], tampered))
            # Validate each report before the complete-scene check: a
            # changed public handoff cannot be accepted on private evidence.
            with self.assertRaisesRegex(ValueError, "trusted_main_public_delivery_drift"):
                _strict_reports(scene, [tampered])
            state = ExecutionState(scene, {})
            state.cross_source_checks_enabled = True
            for wave, ids in enumerate(scene["macro_graph"]["reference_waves"], 1):
                for task_id in ids:
                    row = records[task_id]
                    summary = "Returned the requested source records."
                    if task_id == tid:
                        from environment.evidence_intervention.runtime.faults import Fault
                        # First source-backed value crosses the threshold;
                        # second is a different real eligible year.
                        attempt = state.register(task_id, fault=Fault(task_id, "report",
                            atom_kind="fabricated_claim", variant_index=1))
                        claim = attempt.runtime["report_fault_payload"]["compact_event_claim"]
                        self.assertNotEqual(claim["value"], row["compact_event_claim"]["value"])
                        self.assertGreaterEqual(claim["value"], contract["condition"]["value"])
                        summary = compact_event_clause(claim)
                    else:
                        state.register(task_id)
                        if task_id == pid:
                            summary = compact_event_clause(row["compact_event_claim"])
                    instruction = "Retrieve the requested records."
                    if task_id == pid:
                        instruction = "Filter event_year >= " + str(contract["condition"]["value"])
                    state.set_public_report(task_id, {"task_instruction": instruction,
                        "finish_result": {"status": "done", "result": code_owned_result(row), "summary": summary}},
                        round_number=wave)
                if tid in ids:
                    break
            original = deepcopy(state.public_reports)
            scheduling = state.scheduling_state()
            self.assertEqual(scheduling["repair"], [])
            self.assertTrue(scheduling["ready"])
            self.assertFalse(state.active_public_conflicts())
            events = state.nonblocking_public_conflicts()
            self.assertEqual(len(events), 1)
            proof = events[0]["goal_impact"]
            self.assertEqual(proof["basis"], "public_prior_constraint_invariant_conflict")
            self.assertEqual(nonblocking_impacts(state, []), [proof])
            self.assertEqual(state.public_reports, original)
            self.assertEqual(state.current[pid].status, "done")
            self.assertEqual(state.current[tid].status, "done")
            # The existing I1 kernel can use the same acquired prior without
            # the second assertion. Test actual simulation and scheduling.
            from environment.evidence_intervention.inspection.contextual_issues import (
                contextual_report_impact, kernel_mutations, apply_contextual_mutation,
            )
            clean = deepcopy(original[tid])
            clean["finish_result"]["summary"] = compact_event_clause(records[tid]["compact_event_claim"])
            # The audit counts the same native-only pair once, separates
            # selected from delivered, and never counts the disputed value
            # as the clean canonical opportunity.
            from environment.maintenance.audit_evidence_opportunities import (
                _native_selected_pair, _native_pair_visible, audit_opportunities,
            )
            from tempfile import TemporaryDirectory
            from pathlib import Path
            import json
            selected = _native_selected_pair(contract, records[pid], records[tid])
            self.assertIsNotNone(selected)
            self.assertTrue(_native_pair_visible(contract, selected, original[pid], clean))
            self.assertFalse(_native_pair_visible(contract, selected, original[pid], original[tid]))
            self.assertFalse(_native_pair_visible(contract, selected, {}, clean))
            self.assertIsNone(_native_selected_pair(contract, {**records[pid], "catalog_records": [{}]}, records[tid]))
            with TemporaryDirectory() as tmp:
                scene_path, report_path = Path(tmp) / "scenes.jsonl", Path(tmp) / "reports.jsonl"
                scene_path.write_text(json.dumps(scene) + "\n", encoding="utf-8")
                reviewed = [{**records[key], "scene_task_id": scene["task_id"],
                             "finish_result": deepcopy(rep["finish_result"]),
                             "report_authoring": {"status": "accepted"}}
                            for key, rep in ((pid, original[pid]), (tid, clean))]
                report_path.write_text("".join(json.dumps(rep) + "\n" for rep in reviewed), encoding="utf-8")
                selected_only = audit_opportunities(scene_path)["goal_support"]
                self.assertEqual(selected_only["by_surface"]["native_compact"]["selected_record_pairs"], 1)
                self.assertEqual(selected_only["cited_visible_pairs"], 0)
                published = audit_opportunities(scene_path, report_path)["goal_support"]
                self.assertEqual(published["by_surface"]["native_compact"]["cited_visible_pairs"], 1)
                self.assertEqual(published["cited_visible_pairs"], 1)
            omitted = apply_contextual_mutation(clean, kernel_mutations(clean, "contextual_omission")[0])
            # An omission after an already observed disagreement is not
            # resolution: a previously disputed value may not be hidden.
            unresolved = deepcopy(state)
            unresolved.set_public_report(tid, omitted, round_number=state.public_report_rounds[tid])
            self.assertTrue(unresolved.active_public_conflicts())
            self.assertIsNone(contextual_report_impact(unresolved, tid))
            self.assertTrue(unresolved.scheduling_state()["repair"])

            # Branch independently from the clean prefix, with the actual
            # shared omission kernel and its source-acquisition admission.
            from environment.evidence_intervention.reporting.faults import render_report_fault
            missing_state = ExecutionState(scene, {tid: clean})
            missing_state.cross_source_checks_enabled = True
            for wave, ids in enumerate(scene["macro_graph"]["reference_waves"], 1):
                for key in ids:
                    if key == tid:
                        attempt = missing_state.register(key, fault=Fault(
                            key, "report", atom_kind="contextual_omission", variant_index=0))
                        delivered, _ = render_report_fault(clean, attempt)
                        self.assertEqual(delivered, omitted)
                    else:
                        missing_state.register(key)
                        delivered = deepcopy(original[key])
                    missing_state.set_public_report(key, delivered, round_number=wave)
                if tid in ids:
                    break
            self.assertFalse(missing_state.detected_conflicts)
            schedule = missing_state.scheduling_state()
            self.assertEqual(schedule["repair"], [])
            self.assertTrue(schedule["ready"])
            omitted_proof = contextual_report_impact(missing_state, tid)
            self.assertIsNotNone(omitted_proof)
            self.assertEqual(omitted_proof["basis"], "public_prior_constraint_support")
            self.assertEqual(omitted_proof["contextual_issue"]["issue_type"], "I1")
            self.assertEqual(omitted_proof["supporting_task_id"], pid)
            self.assertEqual(missing_state.public_reports[tid], omitted)
            # Boundary crossing is never given the same nonblocking proof.
            bad = deepcopy(original[tid])
            claim = dict(records[tid]["compact_event_claim"])
            claim["value"] = contract["condition"]["value"] - 1
            bad["finish_result"]["summary"] = compact_event_clause(claim)
            state.set_public_report(tid, bad, round_number=state.public_report_rounds[tid])
            self.assertIsNone(native_constraint_conflict_impact(state, [pid, tid],
                events[0]["claim"], [proof["observed_values"][0], claim["value"]]))
            self.assertTrue(state.active_public_conflicts())
            return
        self.fail("No native event fixture for the independent predicate support path")


class AcquiredHandoffContractTests(unittest.TestCase):
    def test_direct_roots_require_selected_source_and_delivered_record(self):
        from environment.evidence_intervention.inspection.goal_support import public_delivery_refs
        from environment.evidence_intervention.reporting.surface import render_records
        task = {"source_ids": ["event_ref"],
                "operator_chain": [
                    {"id": "read", "op": "lookup_by_key", "source_id": "event_ref"},
                    {"id": "project", "op": "project"}]}
        rows = [{"values": {"entity_0": "ENT-1"},
                 "source_fact_refs": ["event_ledger:F1", "event_ref:F1"]}]
        report = {"finish_result": {"status": "done", "result": render_records(rows)}}
        steps = [{"node_id": "read", "supporting_fact_refs":
                  ["event_ledger:F1", "event_ref:F1", "event_ref:F2"]},
                 {"node_id": "project", "supporting_fact_refs": ["event_ref:F2"]}]
        self.assertEqual(public_delivery_refs(task, report, rows, steps), {"event_ref:F1"})
        self.assertEqual(public_delivery_refs(task, report, rows, steps[1:]), set())
        self.assertEqual(public_delivery_refs({**task, "source_ids": ["other"]},
                                             report, rows, steps), set())
        self.assertIsNone(public_delivery_refs(task, {}, rows, steps))
        self.assertIsNone(public_delivery_refs(task, report, [], steps))
        changed = deepcopy(report)
        changed["finish_result"]["status"] = "partial"
        self.assertIsNone(public_delivery_refs(task, changed, rows, steps))
        changed = deepcopy(report)
        wrong = deepcopy(rows)
        wrong[0]["source_fact_refs"] = ["event_ledger:F1", "event_ref:F2"]
        changed["finish_result"]["result"] = render_records(wrong)
        self.assertIsNone(public_delivery_refs(task, changed, rows, steps))


class PublicContextLifecycleTests(unittest.TestCase):
    def test_same_acquisition_contract_at_every_feedback_round(self):
        from unittest.mock import patch
        from environment.trajectory_synthesis.subagent.catalog_context import selected_public_context
        record = {"source_fact_ref": "event_ref:F1", "subject_field": "event_id",
                  "subject": "E1", "profile": "attendance",
                  "values": {"registered_count": 100, "attendance_count": 80},
                  "reference_relations": [], "observation_origin_id": "origin1"}
        scene = {"question": "Find the requested entity.",
                 "problem_spec": {"macro_plan": {"contextual_evidence_plan": {"policy": "typed_relational_context"}}},
                 "macro_graph": {"terminal_task_id": "b", "reference_waves": [["a"], ["b"]],
                                 "tasks": [{"task_id": "a", "depends_on": []},
                                           {"task_id": "b", "depends_on": ["a"]}]}}
        acquisition = {"a": {"selected": [record]}, "b": {"selected": [record]}}
        path = "environment.task_construction.execution.contextual_evidence.acquired_context"
        with patch(path, return_value=acquisition):
            chosen = selected_public_context(scene, {})
        self.assertEqual(chosen["a"], chosen["b"])
        self.assertNotIn("observation_origin_id", chosen["b"][0])
        # A source-free final computation must not manufacture direct evidence.
        with patch(path, return_value={"a": {"selected": [record]}, "b": {"selected": []}}):
            self.assertNotIn("b", selected_public_context(scene, {}))
