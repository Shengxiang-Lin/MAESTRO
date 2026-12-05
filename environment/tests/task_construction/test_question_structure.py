"""Regress budget-driven planning and independent clean evidence obligations."""
import unittest

from environment.task_construction.planning.goal_plan import (
    compose_goal_plan, validate_macro_task_range,
)
from environment.task_construction.planning.evidence_plan import JOINT_CANDIDATES


class StructuralStage1Tests(unittest.TestCase):
    def test_macro_budget_and_joint_obligation(self):
        for ordinal in range(24):
            plan = compose_goal_plan(seed=17, ordinal=ordinal, hops=3,
                goal_keys=("birthplace", "containedinplace", "containedinplace"),
                relation_profile=JOINT_CANDIDATES, macro_task_range=(9, 12))
            self.assertTrue(9 <= len(plan["macro_tasks"]) <= 12)
            self.assertEqual(plan["macro_task_range"], [9, 12])
            self.assertEqual(plan["information_requirements"]["source_access"], ["browse"] * 3)
            self.assertEqual(plan["difficulty_sampling_policy"], "macro_budget_v1")
        with self.assertRaises(ValueError):
            validate_macro_task_range([12, 9])

    def test_ungraded_native_replay_and_clean_relation_audit(self):
        from environment.tests.task_fixtures import question_graph as fixture
        from environment.task_construction.planning.task_plan import make_spec
        from environment.task_construction.authoring.question import reference_question
        from environment.task_construction.auditing.quality import compile_and_validate, validate_replay
        from environment.task_construction.pipeline import quality_report
        scenes = []
        for ordinal in range(30):
            try:
                spec = make_spec(fixture(), seed=17, ordinal=ordinal,
                                 macro_task_range=(9, 12))
                scene = compile_and_validate(spec, reference_question(spec))
            except ValueError:
                continue
            self.assertEqual(spec["difficulty_target"], "ungraded")
            self.assertTrue(9 <= scene["macro_graph"]["macro_task_count"] <= 12)
            self.assertTrue(scene["difficulty_audit"]["realized_evidence_relations"]["passed"])
            self.assertEqual(validate_replay(scene)["status"], "valid")
            scenes.append(scene)
            if len(scenes) >= 6:
                break
        self.assertGreaterEqual(len(scenes), 6)
        self.assertEqual(quality_report(scenes, no_progress=True)
                         ["realized_evidence_relations"]["passed"], len(scenes))


    def test_joint_membership_shapes_vary_without_relaxing_necessity(self):
        from environment.tests.task_fixtures import question_graph as fixture
        from environment.task_construction.planning.task_plan import make_spec
        from environment.task_construction.authoring.question import reference_question
        from environment.task_construction.auditing.quality import compile_and_validate, validate_replay
        shapes = set()
        accepted = 0
        for ordinal in range(18):
            try:
                spec = make_spec(fixture(), seed=17, ordinal=ordinal,
                                 macro_task_range=(9, 12), joint_candidate_probability=1.0)
                scene = compile_and_validate(spec, reference_question(spec))
            except ValueError:
                continue
            audit = scene["difficulty_audit"]["evidence_relation_audit"]
            self.assertTrue(audit["passed"])
            self.assertEqual(audit["single_membership_substitution_opportunities"], 3)
            self.assertEqual(validate_replay(scene)["status"], "valid")
            shapes.add(tuple(audit["candidate_set_sizes"]))
            accepted += 1
        self.assertGreaterEqual(accepted, 12)
        self.assertGreater(len(shapes), 1)


    def test_compact_event_claims_are_source_local_and_cross_wave(self):
        from copy import deepcopy
        from collections import Counter
        from environment.tests.task_fixtures import question_graph as fixture, canonical_reviewed_rows
        from environment.trajectory_synthesis.subagent.visible_evidence import compact_event_clause
        from environment.trajectory_synthesis.main.trajectory_builder import build_canonical_episode
        from environment.task_construction.planning.task_plan import make_spec
        from environment.task_construction.authoring.question import reference_question
        from environment.task_construction.auditing.quality import compile_and_validate, validate_replay
        from environment.task_construction.auditing.evidence_relations import audit_realized_relations, observation_claims
        from environment.trajectory_synthesis.subagent.realize import realize_scene
        rejected = Counter()
        for ordinal in range(40):
            try:
                spec = make_spec(fixture(), seed=17, ordinal=ordinal)
            except ValueError:
                continue
            if spec["macro_plan"]["mode"] != "event":
                continue
            try:
                scene = compile_and_validate(spec, reference_question(spec))
            except ValueError:
                continue
            reports = canonical_reviewed_rows(scene)
            for row in reports:
                claim = row.get("compact_event_claim")
                if claim:
                    row["finish_result"]["summary"] = compact_event_clause(claim)
            episode, _, canonical_audits, status = build_canonical_episode(scene, reports)
            if status["status"] != "accepted":
                rejected[status.get("cause", "canonical_rejected")] += 1
                continue
            target = next(t for t in scene["macro_graph"]["tasks"]
                          if t["source_ids"] == ["event_ref"])
            parent = next(t for t in scene["macro_graph"]["tasks"]
                          if t["source_ids"] == ["event_ledger"])
            wave_by_task = {tid: a["round"] for a in canonical_audits
                            for tid in a["newly_delivered_macro_ids"]}
            if (parent["task_id"] not in wave_by_task
                    or target["task_id"] not in wave_by_task
                    or wave_by_task[parent["task_id"]] >= wave_by_task[target["task_id"]]):
                rejected["no_delivered_cross_wave_pair"] += 1
                continue
            break
        else:
            self.fail(f"No admitted compact event Scene: {dict(rejected)}")
        plan = spec["macro_plan"]
        field = plan["condition"]["field"]
        audit = scene["difficulty_audit"]["realized_evidence_relations"]
        self.assertTrue(audit["passed"])
        self.assertEqual(audit["cross_wave_overlap_pairs"], 2)
        self.assertEqual(audit["independent_shared_claims"], 2)
        self.assertTrue({"event_year", "event_status"} <= {
            pair["claim_attribute"] for pair in audit["claim_overlap_pairs"]})
        self.assertTrue({"event_year", "event_status"} <= set(plan["source_schemas"]["event_ref"]))
        pair = next(p for p in audit["claim_overlap_pairs"]
                    if p["claim_attribute"] == field)
        self.assertEqual(len(pair["witness_claim_ids"]), 1)
        self.assertNotIn(field, next(t["output_schema"] for t in plan["macro_tasks"]
                                     if t["operation"] == "event_reference"))
        self.assertEqual(validate_replay(scene)["status"], "valid")
        trusted = realize_scene(scene)
        record = next(r for r in trusted["macro_tasks"]
                      if r["authorized_source_ids"] == ["event_ref"])
        self.assertTrue(any(field in atom["values"]
            for step in record["trace_summary"]["steps"]
            for atom in step["evidence_atoms"] if atom["source_id"] == "event_ref"))
        changed = deepcopy(scene)
        task = next(t for t in changed["task_feedback"] if t["used_source_ids"] == ["event_ref"])
        refs = set(task["fact_refs"])
        obs = next(o for o in changed["world"]["sources"]["event_ref"]["observations"]
                   if refs.intersection(o["fact_refs"]))
        atoms = observation_claims("event_ref", obs, plan)
        self.assertEqual(len(atoms), 3)
        self.assertTrue({"event_year", "event_status", "entity_0"} ==
                        {atom["attribute"] for atom in atoms})
        # Both claims originate in the selected source record, but only
        # the explicitly requested predicate is a goal obligation.
        from environment.task_construction.execution.field_contract import prior_constraint_support
        other_field = "event_year" if field == "event_status" else "event_status"
        self.assertIsNotNone(prior_constraint_support(scene, task["task_id"], field))
        self.assertIsNone(prior_constraint_support(scene, task["task_id"], other_field))
        obs["values"][field] = "wrong" if field == "event_status" else -1
        self.assertFalse(audit_realized_relations(changed)["passed"])
        self.assertEqual(validate_replay(changed)["status"], "invalid")


        # Perturb the already delivered source-local compact claim, never
        # a planned but unexecuted reference wave.
        from environment.evidence_intervention.trajectory_builder import build_faulted_decision
        from environment.evidence_intervention.runtime.faults import Fault
        fork = wave_by_task[target["task_id"]] + 1
        branch, turns, audit = build_faulted_decision(
            scene, reports, episode, branch_round=fork,
            faults=[Fault(target["task_id"], "report", atom_kind="fabricated_claim")])
        self.assertEqual(audit["outcome"], "single_turn_planned")
        event = next(e for e in audit["runtime"]["detected_conflicts"]
                     if e["kind"] == "explicit_independent_claim_disagreement")
        self.assertEqual(event["claim"]["attribute"], field)
        self.assertEqual(event["conflict_timing"], "delayed")
        decision = audit["decision_audit"][0]["task_ids"]
        self.assertIn(parent["task_id"], decision)
        self.assertNotIn(target["task_id"], decision)
        self.assertTrue(audit["trusted_prior_history_preserved"])


    def test_compact_goal_budget_does_not_change_evidence_demands(self):
        from copy import deepcopy
        from environment.task_construction.planning.goal_plan import (
            CONTEXTUAL_DELIVERY, RELATIONAL_DELIVERY, DEFAULT_MACRO_TASK_RANGE,
        )
        from environment.task_construction.planning.task_plan import make_spec
        from environment.tests.task_fixtures import question_graph as fixture
        from environment.task_construction.authoring.question import reference_question
        from environment.task_construction.auditing.quality import compile_and_validate, validate_replay
        from environment.task_construction.auditing.quality_metrics import summarize_decision_opportunities
        from environment.trajectory_synthesis.subagent.realize import realize_scene
        from environment.evidence_intervention.state_machine import ExecutionState

        self.assertEqual(DEFAULT_MACRO_TASK_RANGE, (5, 12))
        sizes = []
        for ordinal in range(48):
            args = dict(seed=17, ordinal=ordinal, hops=3,
                        goal_keys=("birthplace", "containedinplace", "containedinplace"),
                        macro_task_range=DEFAULT_MACRO_TASK_RANGE)
            base = compose_goal_plan(**args)
            richer = compose_goal_plan(**args, delivery_policy=CONTEXTUAL_DELIVERY)
            sizes.append(len(richer["macro_tasks"]))
            self.assertEqual(base["goal_spec"], richer["goal_spec"])
            self.assertEqual(base["information_requirements"], richer["information_requirements"])
            self.assertEqual(len(base["macro_tasks"]), len(richer["macro_tasks"]))
            for a, b in zip(base["macro_tasks"], richer["macro_tasks"]):
                for field in ("macro_id", "operation", "depends_on", "source_scope"):
                    self.assertEqual(a[field], b[field])
                self.assertTrue(set(a["output_schema"]) <= set(b["output_schema"]))
        self.assertLess(min(sizes), 9)
        self.assertGreaterEqual(min(sizes), 5)
        self.assertLessEqual(max(sizes), 12)

        scenes = []
        covered = set()
        for ordinal in range(30):
            try:
                spec = make_spec(fixture(), seed=17, ordinal=ordinal)
                scene = compile_and_validate(spec, reference_question(spec))
            except ValueError:
                continue
            plan = spec["macro_plan"]
            self.assertEqual(plan["delivery_policy"], RELATIONAL_DELIVERY)
            self.assertEqual(validate_replay(scene)["status"], "valid")
            graph = scene["macro_graph"]
            products = {r["task_id"]: r for r in scene["task_feedback"]}
            reports = {r["macro_task_id"]: r for r in realize_scene(scene)["macro_tasks"]}
            state = ExecutionState(scene, {})
            for planned, compiled in zip(plan["macro_tasks"], graph["tasks"]):
                field = {"identify_project": "project_name",
                         "qualifying_event": "event_name"}.get(planned["operation"])
                if field is None:
                    continue
                self.assertIn(field, compiled["outputs"]["typed_relation"])
                for row in products[compiled["task_id"]]["workproduct"]:
                    self.assertIsInstance(row["values"][field], str)
                self.assertIn(field, reports[compiled["task_id"]]["output_schema"])
                # Descriptive values are not source access keys. The actual
                # consumer must not require them to advance the goal.
                for child in graph["tasks"]:
                    if compiled["task_id"] in child["depends_on"]:
                        if all(step["op"] in {"lookup_by_key", "project"}
                               for step in child["operator_chain"]):
                            self.assertNotIn(field, state.required_parent_fields(child, compiled["task_id"]))
                covered.add(field)
            scenes.append(scene)
            if covered == {"project_name", "event_name"} and len(scenes) >= 3:
                break
        self.assertEqual(covered, {"project_name", "event_name"})
        metrics = summarize_decision_opportunities(scenes)["macro_granularity"]
        self.assertGreater(metrics["primitive_ops_per_macro"], 1)
        self.assertEqual(metrics["contextual_delivery_field_counts"]["project_name"], len(scenes))
        self.assertGreater(metrics["contextual_delivery_field_counts"]["event_name"], 0)


    def test_grouped_measurement_goals_preserve_sources_and_gold(self):
        from environment.task_construction.planning.goal_plan import (
            CONTEXTUAL_DELIVERY, RELATIONAL_DELIVERY, evaluate_goal_value,
        )
        from environment.task_construction.planning.task_plan import make_spec
        from environment.tests.task_fixtures import question_graph as fixture
        from environment.task_construction.authoring.question import reference_question
        from environment.task_construction.auditing.quality import compile_and_validate, validate_replay
        from environment.task_construction.auditing.quality_metrics import summarize_decision_opportunities
        from environment.trajectory_synthesis.subagent.realize import realize_scene

        scenes = []
        layouts = set()
        for ordinal in range(80):
            try:
                spec = make_spec(fixture(), seed=17, ordinal=ordinal)
                plan = spec["macro_plan"]
                if not {"metric_a", "metric_b"} <= set(plan["goal_spec"]["source_fields"]):
                    continue
                scene = compile_and_validate(spec, reference_question(spec))
            except ValueError:
                continue
            self.assertEqual(plan["delivery_policy"], RELATIONAL_DELIVERY)
            previous = compose_goal_plan(seed=17, ordinal=ordinal, hops=plan["hops"],
                goal_keys=tuple(plan["goal_recipe_keys"]), relation_profile=plan["relation_profile"],
                macro_task_range=plan["macro_task_range"], delivery_policy=CONTEXTUAL_DELIVERY)
            self.assertEqual(plan["goal_spec"], previous["goal_spec"])
            world = plan["world_binding"]["world_model"]["goal_measurements"]
            expected = evaluate_goal_value(
                world["by_case"][plan["world_binding"]["target_case"]], plan["goal_spec"])
            self.assertEqual(scene["gold_answer"][0]["answer"], expected)
            self.assertEqual(validate_replay(scene)["status"], "valid")
            graph = scene["macro_graph"]
            grouped = [t for t in graph["tasks"]
                       if t["source_ids"] == ["metric_a", "metric_b"]]
            layouts.add(bool(grouped))
            if grouped:
                self.assertEqual(len(grouped), 1)
                task = grouped[0]
                self.assertFalse(task["depends_on"])
                self.assertEqual({step["source_id"] for step in task["operator_chain"]
                                  if step["op"] == "scan"}, {"metric_a", "metric_b"})
                self.assertEqual(set(task["outputs"]["typed_relation"]),
                                 set(plan["goal_spec"]["source_fields"]["metric_a"]) |
                                 set(plan["goal_spec"]["source_fields"]["metric_b"]))
                feedback = next(r for r in scene["task_feedback"]
                                if r["task_id"] == task["task_id"])
                self.assertTrue(feedback["workproduct"])
                for row in feedback["workproduct"]:
                    self.assertTrue({"metric_a", "metric_b"} <= {
                        ref.split(":", 1)[0] for ref in row["source_fact_refs"]})
                reports = realize_scene(scene)["macro_tasks"]
                report = next(r for r in reports if r["macro_task_id"] == task["task_id"])
                self.assertEqual(set(report["authorized_source_ids"]), {"metric_a", "metric_b"})
            scenes.append(scene)
            if layouts == {True, False}:
                break
        self.assertEqual(layouts, {True, False})
        self.assertGreater(summarize_decision_opportunities(scenes)["macro_granularity"]
                           ["grouped_measurement_macros"], 0)


    def test_relation_chain_delivery_preserves_goal_and_direct_witnesses(self):
        from copy import deepcopy
        from environment.task_construction.planning.goal_plan import (
            GROUPED_DELIVERY, RELATIONAL_DELIVERY, contextual_output_fields,
        )
        from environment.task_construction.planning.task_plan import make_spec
        from environment.tests.task_fixtures import question_graph as fixture
        from environment.task_construction.authoring.question import reference_question
        from environment.task_construction.auditing.quality import compile_and_validate, validate_replay
        from environment.task_construction.auditing.evidence_relations import audit_delivered_relation_chains
        from environment.trajectory_synthesis.subagent.realize import realize_scene

        for ordinal in range(80):
            try:
                spec = make_spec(fixture(), seed=17, ordinal=ordinal)
                plan = spec["macro_plan"]
                retained = [(t, contextual_output_fields(t, RELATIONAL_DELIVERY,
                    terminal=t["macro_id"] == plan["terminal_macro_id"]))
                    for t in plan["macro_tasks"] if t["operation"] == "follow_yago"]
                retained = [(t, fields) for t, fields in retained if fields]
                if not retained:
                    continue
                scene = compile_and_validate(spec, reference_question(spec))
            except ValueError:
                continue
            break
        else:
            self.fail("No nonterminal multi-hop delivery compiled")
        previous = compose_goal_plan(
            seed=17, ordinal=ordinal, hops=plan["hops"],
            goal_keys=tuple(plan["goal_recipe_keys"]),
            relation_profile=plan["relation_profile"],
            macro_task_range=plan["macro_task_range"],
            delivery_policy=GROUPED_DELIVERY,
            acquisition_policy=plan.get("acquisition_policy"))
        self.assertEqual(previous["goal_spec"], plan["goal_spec"])
        self.assertEqual(previous["information_requirements"], plan["information_requirements"])
        self.assertEqual(len(previous["macro_tasks"]), len(plan["macro_tasks"]))
        for a, b in zip(previous["macro_tasks"], plan["macro_tasks"]):
            for key in ("macro_id", "operation", "depends_on", "source_scope"):
                self.assertEqual(a[key], b[key])
        self.assertEqual(plan["macro_tasks"][-1]["output_schema"],
                         previous["macro_tasks"][-1]["output_schema"])
        self.assertEqual(validate_replay(scene)["status"], "valid")
        audit = audit_delivered_relation_chains(scene)
        self.assertTrue(audit["passed"])
        self.assertGreater(audit["verified_dependency_links"], 0)
        task, fields = retained[0]
        tid = "work_" + task["macro_id"]
        report = next(r for r in realize_scene(scene)["macro_tasks"]
                      if r["macro_task_id"] == tid)
        self.assertTrue(set(fields) <= set(report["output_schema"]))
        changed = deepcopy(scene)
        feedback = next(r for r in changed["task_feedback"] if r["task_id"] == tid)
        feedback["workproduct"][0]["values"][next(iter(fields))] = "unobserved_object"
        self.assertFalse(audit_delivered_relation_chains(changed)["passed"])
        changed = deepcopy(scene)
        feedback = next(r for r in changed["task_feedback"] if r["task_id"] == tid)
        sid = task["source_scope"][0]
        row = feedback["workproduct"][0]
        row["source_fact_refs"] = [ref for ref in row["source_fact_refs"]
                                   if not ref.startswith(sid + ":")]
        self.assertFalse(audit_delivered_relation_chains(changed)["passed"])


    def test_scoped_observation_delivery_uses_executed_source_rows(self):
        from copy import deepcopy
        from environment.tests.task_fixtures import question_graph as fixture
        from environment.task_construction.planning.task_plan import make_spec
        from environment.task_construction.authoring.question import reference_question
        from environment.task_construction.auditing.quality import compile_and_validate, validate_replay
        from environment.task_construction.auditing.evidence_relations import audit_scoped_observation_delivery
        from environment.task_construction.auditing.report import quality_report

        for ordinal in range(80):
            try:
                spec = make_spec(fixture(), seed=17, ordinal=ordinal)
                if "observation_log" not in spec["macro_plan"]["goal_spec"]["source_fields"]:
                    continue
                scene = compile_and_validate(spec, reference_question(spec))
            except ValueError:
                continue
            break
        else:
            self.fail("No executable observation-ledger scene compiled")
        before = deepcopy(scene)
        audit = audit_scoped_observation_delivery(scene)
        self.assertTrue(audit["passed"])
        self.assertGreater(audit["entities_with_multiple_years"], 0)
        self.assertEqual(audit["checked_observation_rows"], audit["distinct_observation_scopes"])
        self.assertEqual(audit["checked_observation_rows"], audit["distinct_cited_origins"])
        metrics = quality_report([scene], no_progress=True)["realized_evidence_relations"]["scoped_observation_delivery"]
        self.assertEqual(metrics["passed"], 1)
        self.assertEqual(metrics["distinct_observation_scopes"], audit["distinct_observation_scopes"])
        self.assertEqual(scene, before)
        self.assertEqual(validate_replay(scene)["status"], "valid")

        tid = next(t["task_id"] for t in scene["macro_graph"]["tasks"]
                   if "observation_log" in t["source_ids"])
        delivery = next(r for r in scene["task_feedback"] if r["task_id"] == tid)
        delivery["workproduct"][0]["values"]["observation_year"] += 1
        self.assertFalse(audit_scoped_observation_delivery(scene)["passed"])


    def test_mixed_measurement_access_is_executable_and_frozen(self):
        from copy import deepcopy
        from environment.task_construction.planning.goal_plan import (
            DIVERSE_ACQUISITION, RELATIONAL_DELIVERY, evaluate_goal_value,
        )
        from environment.task_construction.planning.task_plan import make_spec, validate_spec
        from environment.tests.task_fixtures import question_graph as fixture
        from environment.task_construction.authoring.question import reference_question
        from environment.task_construction.auditing.quality import compile_and_validate, validate_replay
        from environment.task_construction.auditing.quality_metrics import summarize_decision_opportunities

        observed = {}
        layouts = {("browse", "browse"), ("browse", "keyed_lookup"),
                   ("keyed_lookup", "browse"), ("keyed_lookup", "keyed_lookup")}
        for ordinal in range(160):
            try:
                spec = make_spec(fixture(), seed=17, ordinal=ordinal)
            except ValueError:
                continue
            plan = spec["macro_plan"]
            self.assertEqual(plan["acquisition_policy"], DIVERSE_ACQUISITION)
            access = plan["measurement_access"]
            if not {"metric_a", "metric_b"} <= set(access):
                continue
            pattern = (access["metric_a"], access["metric_b"])
            if pattern in observed:
                continue
            scene = compile_and_validate(spec, reference_question(spec))
            self.assertEqual(validate_replay(scene)["status"], "valid")
            previous = compose_goal_plan(
                seed=17, ordinal=ordinal, hops=plan["hops"],
                goal_keys=tuple(plan["goal_recipe_keys"]),
                relation_profile=plan["relation_profile"],
                macro_task_range=plan["macro_task_range"],
                delivery_policy=RELATIONAL_DELIVERY,
            )
            self.assertEqual(previous["goal_spec"], plan["goal_spec"])
            self.assertEqual(len(previous["macro_tasks"]), len(plan["macro_tasks"]))
            binding = plan["world_binding"]
            row = binding["world_model"]["goal_measurements"]["by_case"][binding["target_case"]]
            self.assertEqual(scene["gold_answer"][0]["answer"],
                             evaluate_goal_value(row, plan["goal_spec"]))
            catalog = {s["source_id"]: s for s in spec["sources"]}
            graph = scene["macro_graph"]["tasks"]
            entity_mid = next(t["task_id"] for t in graph if
                              "entity_final" in t["outputs"]["typed_relation"]
                              and any(s.startswith("relation_") for s in t["source_ids"]))
            products = {r["task_id"]: r for r in scene["task_feedback"]}
            for sid in ("metric_a", "metric_b"):
                task = next(t for t in graph if sid in t["source_ids"])
                ops = [n["op"] for n in task["operator_chain"] if n.get("source_id") == sid]
                mode = access[sid]
                self.assertEqual(catalog[sid]["access_mode"], mode)
                if mode == "keyed_lookup":
                    self.assertEqual(ops, ["lookup_by_key"])
                    self.assertEqual(task["depends_on"], [entity_mid])
                    self.assertIn(catalog[sid]["modality"], {"text", "table"})
                    self.assertEqual(catalog[sid]["key_field"], "entity_final")
                    self.assertEqual({r["values"]["entity_final"] for r in
                                      products[task["task_id"]]["workproduct"]}, {row["entity_final"]})
                else:
                    self.assertEqual(ops, ["scan"])
                    self.assertFalse(task["depends_on"])
            tampered = deepcopy(spec)
            tampered["macro_plan"]["measurement_access"]["metric_a"] = (
                "browse" if pattern[0] == "keyed_lookup" else "keyed_lookup")
            self.assertIn("task_plan_frozen_hash_mismatch", validate_spec(tampered))
            observed[pattern] = scene
            if set(observed) == layouts:
                break
        self.assertEqual(set(observed), layouts)
        stats = summarize_decision_opportunities(list(observed.values()))["measurement_acquisition"]
        self.assertEqual(stats["source_access_counts"], {"browse": 4, "keyed_lookup": 4})
        self.assertEqual(len(stats["scene_access_layouts"]), 4)


    def test_diverse_event_thresholds_preserve_route_and_frozen_legacy_plan(self):
        from environment.task_construction.planning.evidence_plan import (
            BLIND_EVENTS, DIVERSE_EVENT_ELIGIBILITY, EVENT_YEAR_THRESHOLDS,
        )
        from environment.task_construction.execution.task_plan_runtime import _condition_rows
        from environment.task_construction.authoring.question import _unlicensed_task_plan_condition
        thresholds = set()
        for ordinal in range(60):
            args = dict(seed=17, ordinal=ordinal, hops=3,
                        goal_keys=("birthplace", "containedinplace", "containedinplace"))
            old = compose_goal_plan(**args, evidence_sampling_policy=BLIND_EVENTS)
            new = compose_goal_plan(**args, evidence_sampling_policy=DIVERSE_EVENT_ELIGIBILITY)
            self.assertEqual(old["macro_tasks"], new["macro_tasks"])
            self.assertEqual(old["goal_spec"], new["goal_spec"])
            self.assertEqual(old["mode"], new["mode"])
            condition = new["condition"]
            if not condition or condition["field"] != "event_year":
                self.assertEqual(old["condition"], condition)
                continue
            self.assertEqual(old["condition"]["value"], 2025)
            year = condition["value"]
            thresholds.add(year)
            good, other = _condition_rows(new)
            self.assertGreaterEqual(good["event_year"], year)
            self.assertLess(other["event_year"], year)
            self.assertEqual(good["event_status"], other["event_status"])
            self.assertEqual(new["information_requirements"]["requested"]["event_eligibility"], condition)
            self.assertEqual(_unlicensed_task_plan_condition(f"Use the review event in or after {year}.", new), [])
            self.assertIn("task_plan_exclusive_year_threshold",
                          _unlicensed_task_plan_condition(f"Use the review event after {year}.", new))
        self.assertGreaterEqual(len(thresholds), 3)
        self.assertTrue(thresholds <= set(EVENT_YEAR_THRESHOLDS))

    def test_diverse_event_thresholds_compile_and_replay(self):
        from environment.tests.task_fixtures import question_graph as fixture
        from environment.task_construction.planning.task_plan import make_spec
        from environment.task_construction.authoring.question import reference_question, guard_question
        from environment.task_construction.auditing.quality import compile_and_validate, validate_replay
        from environment.task_construction.execution.field_contract import prior_constraint_support
        from environment.task_construction.planning.evidence_plan import DIVERSE_EVENT_ELIGIBILITY
        accepted = []
        for ordinal in range(80):
            try:
                spec = make_spec(fixture(), seed=17, ordinal=ordinal)
                plan = spec["macro_plan"]
                condition = plan["condition"]
                if plan["mode"] != "event" or not condition or condition["field"] != "event_year" or condition["value"] == 2025:
                    continue
                scene = compile_and_validate(spec, reference_question(spec))
            except ValueError:
                continue
            self.assertEqual(plan["evidence_sampling_policy"], DIVERSE_EVENT_ELIGIBILITY)
            self.assertEqual(validate_replay(scene)["status"], "valid")
            self.assertNotIn("task_plan_required_year_missing", guard_question(scene["question"], spec))
            self.assertTrue(scene["difficulty_audit"]["realized_evidence_relations"]["passed"])
            task = next(t for t in scene["macro_graph"]["tasks"] if t["source_ids"] == ["event_ref"])
            self.assertIsNotNone(prior_constraint_support(scene, task["task_id"], "event_year"))
            accepted.append(condition["value"])
            if len(set(accepted)) >= 2:
                break
        self.assertGreaterEqual(len(set(accepted)), 2)


class NativeEventInventoryTests(unittest.TestCase):
    def test_frozen_event_year_diversity_and_native_surface_cohort(self):
        from environment.tests.task_fixtures import question_graph as fixture
        from environment.task_construction.planning.task_plan import make_spec, EVENT_VALUE_DIVERSITY
        from environment.task_construction.authoring.question import reference_question
        from environment.task_construction.auditing.quality import compile_and_validate, validate_replay
        from environment.trajectory_synthesis.subagent.realize import realize_scene
        cohorts = set()
        for ordinal in range(60):
            try:
                spec = make_spec(fixture(), seed=17, ordinal=ordinal)
                plan = spec["macro_plan"]
                if plan.get("event_value_policy") != EVENT_VALUE_DIVERSITY:
                    continue
                scene = compile_and_validate(spec, reference_question(spec))
            except ValueError:
                continue
            self.assertEqual(validate_replay(scene)["status"], "valid")
            threshold = plan["condition"]["value"]
            events = plan["world_binding"]["world_model"]["event_links"]
            self.assertEqual({row["event_year"] for row in events if row["event_role"] == "qualified"},
                             {threshold, threshold + 1})
            self.assertEqual({row["event_year"] for row in events if row["event_role"] == "other"},
                             {threshold - 1})
            scopes = plan["contextual_evidence_plan"]["sources"]
            self.assertEqual("event_ledger" in scopes, "event_ref" in scopes)
            cohorts.add("event_ref" in scopes)
            if "event_ref" not in scopes:
                rows = [r for r in realize_scene(scene)["macro_tasks"]
                        if r["authorized_source_ids"] in (["event_ledger"], ["event_ref"])]
                self.assertEqual(len(rows), 2)
                self.assertTrue(all(r.get("compact_event_claim") and not r.get("catalog_records") for r in rows))
            if cohorts == {True, False}:
                break
        self.assertEqual(cohorts, {True, False})
