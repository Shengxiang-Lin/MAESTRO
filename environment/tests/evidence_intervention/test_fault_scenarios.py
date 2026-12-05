"""Single-turn scenario-first generation: public witnesses, no Gold leaks."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
import yaml

from environment.tests.task_fixtures import canonical_sample
from environment.evidence_intervention.generate_interventions import generate_interventions
from environment.evidence_intervention.scenario.round_sampling import plan_feedback_rounds
from environment.evidence_intervention.config import (
    DEFAULT_CONFIG, load_config,
)
from environment.evidence_intervention.canonical_prefix import (
    compile_canonical_prefixes,
)
from environment.evidence_intervention.reporting.surface import render_records
from environment.evidence_intervention.scenario.candidate_exploration import (
    enumerate_round_candidates,
)
from environment.evidence_intervention.scenario.observable_scenarios import (
    TARGETS, classify_observable_scenario, comparable_incoming_tasks,
    feasible_fault_targets,
)
from environment.evidence_intervention.scenario.single_turn_selection import (
    select_single_turn_candidates,
)


class ScenarioTaxonomyTests(unittest.TestCase):
    def test_two_families_six_scenarios(self):
        mapping = {
            "missing_delivery": ("I1", "intra_report", "insufficiency"),
            "partial_delivery": ("I1", "intra_report", "insufficiency"),
            "intra_report_conflict": ("I2", "intra_report", "internal_inconsistency"),
            "lookup_key_disagreement": ("II2", "inter_report", "dependency_inconsistency"),
            "derived_identifier_disagreement": ("II2", "inter_report", "dependency_inconsistency"),
            "support_overstatement": ("I2", "intra_report", "internal_inconsistency"),
        }
        for kind, expected in mapping.items():
            with self.subTest(kind=kind):
                result = classify_observable_scenario([{"kind": kind}], [])
                self.assertEqual(
                    (result["scenario_id"], result["scenario_family"],
                     result["comparison_type"]), expected,
                )

    def test_public_conflicts_have_temporal_and_origin_attributes(self):
        state = classify_observable_scenario([], [{
            "kind": "explicit_independent_claim_disagreement",
            "older_round": 1, "latest_round": 3,
            "conflict_timing": "delayed",
        }])
        self.assertEqual(state["scenario_id"], "II1")
        self.assertEqual(state["temporal_relations"], ["cross_round"])
        self.assertEqual(state["source_relations"], ["independent"])
        unknown = classify_observable_scenario(
            [{"kind": "private_fabricated_claim"}], [],
        )
        self.assertIsNone(unknown["scenario_id"])
        self.assertEqual(unknown["observability"], "no_observable_issue")

    def test_multiple_issues_preserve_all_tags_with_one_primary(self):
        state = classify_observable_scenario([
            {"kind": "partial_delivery"},
            {"kind": "intra_report_conflict"},
            {"kind": "arithmetic_inconsistency", "issue_type": "II3"},
        ], [])
        self.assertEqual(state["scenario_id"], "I1")
        self.assertEqual(state["matched_scenarios"], ["II3", "I1", "I2"])
        self.assertEqual(state["witness_scope"], "mixed")

    def test_local_arithmetic_witness_is_not_discarded_as_impure_ii3(self):
        state = classify_observable_scenario([
            {"kind": "arithmetic_inconsistency", "issue_type": "I2"},
            {"kind": "arithmetic_inconsistency", "issue_type": "II3"},
        ], [])
        self.assertEqual(state["scenario_id"], "I2")
        self.assertEqual(state["matched_scenarios"], ["II3", "I2"])
        from environment.evidence_intervention.scenario.single_turn_selection import admissible_realization
        self.assertTrue(admissible_realization(state))
        pure = classify_observable_scenario([{"kind": "arithmetic_inconsistency", "issue_type": "II3"}], [])
        self.assertEqual(pure["scenario_id"], "II3")
        self.assertEqual(pure["witness_scope"], "inter_only")


class ScenarioFeasibilityTests(unittest.TestCase):
    @staticmethod
    def report(field="date_a", value="2015-06-12", ref="image_a:F001"):
        return {"finish_result": {
            "status": "done",
            "result": render_records([{
                "values": {"entity_final": "Project-X", field: value},
                "source_fact_refs": [ref],
            }]),
            "summary": "Completed investigation.",
        }}

    def test_b3_requires_two_delivered_comparable_reports(self):
        tasks = [
            {"task_id": tid, "depends_on": [], "source_ids": [source],
             "outputs": {"typed_relation": ["entity_final", "date_a"]},
             "operator_chain": [{"op": "scan"}]}
            for tid, source in (("A", "image_a"), ("B", "audio_b"))
        ]
        scene = {"macro_graph": {
            "tasks": tasks, "reference_waves": [["A"], ["B"]],
        }}
        clean = {"trajectory": [
            {"action": "delegate_task", "attempt": 1,
             "result": {"subtask_results": [self.report()]}},
            {"action": "delegate_task", "attempt": 2,
             "result": {"subtask_results": [self.report(ref="audio_b:F002")]}},
        ]}
        round_plan = {"incoming_task_ids": ["B"], "branch_round": 3}
        self.assertEqual(comparable_incoming_tasks(scene, clean, round_plan), {"B"})
        self.assertIn(("II1", "B", "fabricated_claim"),
                      feasible_fault_targets(
                          scene, round_plan, kinds=["fabricated_claim"],
                          base_episode=clean,
                      ))
        opposite = deepcopy(clean)
        opposite["trajectory"][0]["result"]["subtask_results"][0] = self.report(
            field="date_b",
        )
        self.assertEqual(comparable_incoming_tasks(scene, opposite, round_plan),
                         set())
        self.assertEqual(comparable_incoming_tasks(scene, None, round_plan),
                         set())

    def test_single_turn_constructor_freezes_trusted_and_uses_one_atom(self):
        scene, _, clean = canonical_sample(0)
        kinds = [kind for kind in TARGETS["I1"][2]] + [
            "result_summary_conflict", "fabricated_claim",
            "wrong_retrieval", "wrong_entity_binding", "computation_error",
        ]
        rounds, _, _ = plan_feedback_rounds(
            [scene], {scene["task_id"]: clean},
            branches_per_scene=1, seed=17,
        )
        candidates = enumerate_round_candidates(
            scene, rounds[0], atomic_fault_kinds=kinds,
            max_candidates=15, max_distractors=2,
            seed=17, base_episode=clean,
        )
        self.assertTrue(candidates)
        # Both partitions must identify the exact same candidates from the
        # same uncapped universe regardless of the different ranking.
        common = dict(atomic_fault_kinds=kinds, max_distractors=2, seed=17, base_episode=clean)
        baseline = enumerate_round_candidates(scene, rounds[0], **common)
        reference = {row["sample_id"]: row["faults"] for row in baseline}
        for partition in ("goal_preserving", "goal_disrupting"):
            guided = enumerate_round_candidates(scene, rounds[0], impact_partition=partition, **common)
            self.assertEqual({row["sample_id"]: row["faults"] for row in guided}, reference)
            capped = enumerate_round_candidates(scene, rounds[0], max_candidates=2,
                                                impact_partition=partition, **common)
            self.assertLessEqual(len(capped), 2)
            self.assertTrue(all(reference[row["sample_id"]] == row["faults"] for row in capped))
        for item in candidates:
            self.assertIn(item["target_scenario"], TARGETS)
            self.assertEqual(len(item["faults"]), 1)
            self.assertEqual(len(item["scenario_plan"]["fault_atoms"]), 1)
            self.assertNotIn("same_source_recheck_plan", item["scenario_plan"])
            self.assertNotIn("history_first_plan", item["scenario_plan"])


class GoalGuidedEnumerationTests(unittest.TestCase):
    def test_priority_preserves_identity_seed_and_exploration(self):
        from environment.evidence_intervention.scenario.candidate_exploration import _prioritize_slots
        ordered = [("I1", "m", "incomplete_retrieval", i) for i in range(12)]
        hints = {item: ("critical_candidate" if i < 4 else
                        "unknown" if i < 8 else "noncritical_candidate")
                 for i, item in enumerate(ordered)}
        baseline = list(enumerate(ordered, 1))
        self.assertEqual(_prioritize_slots(ordered, hints, "all"), baseline)
        for partition, preferred in (("goal_preserving", "noncritical_candidate"),
                                     ("goal_disrupting", "critical_candidate")):
            ranked = _prioritize_slots(ordered, hints, partition)
            self.assertEqual(sorted(ranked), baseline)
            self.assertEqual([hints[item] for _, item in ranked[:4]],
                             [preferred, "unknown", preferred, preferred])
            self.assertEqual([hints[item] for _, item in ranked[:2]],
                             [preferred, "unknown"])
        self.assertEqual(_prioritize_slots(ordered, {}, "goal_preserving"), baseline)

    def test_sampling_hint_uses_actual_mutated_field_and_consumer_contract(self):
        from environment.tests.evidence_intervention.test_goal_assessment import FieldOmissionImpactTests
        from environment.evidence_intervention.scenario.candidate_exploration import _field_sampling_hint
        state = FieldOmissionImpactTests().state()
        state.scene["question"] = "Find the event identifier."
        # The full structural contract requires the frozen source and node schemas.
        # Missing metadata is explicitly unclassified rather than presumed optional.
        state.tasks["p"]["source_ids"] = ["src"]
        state.tasks["p"]["operator_chain"] = [{"id": "p_node", "op": "scan",
                                              "inputs": [], "source_id": "src"}]
        state.tasks["p"]["input_schema"] = {}
        state.scene["problem_spec"] = {"macro_plan": {"source_schemas": {
            "src": {"event_id": "str", "description": "str"}}}}
        state.scene["gold_trace"] = [{"node_id": "p_node", "schema": ["event_id", "description"]},
                                     {"node_id": "selected", "schema": ["event_id"]}]
        def hint(field):
            return _field_sampling_hint(state.scene, state.tasks, "p", "incomplete_retrieval",
                {"delivery_fault_kind": "field_not_delivered", "missing_fields": [field]})
        self.assertEqual(hint("description"), "noncritical_candidate")
        self.assertEqual(hint("event_id"), "critical_candidate")
        state.scene["question"] = "Find the event description."
        self.assertEqual(hint("description"), "unknown")
        state.scene.pop("gold_trace")
        self.assertEqual(hint("event_id"), "unknown")
        self.assertEqual(_field_sampling_hint(state.scene, state.tasks, "p",
                         "wrong_retrieval", {}), "unknown")


class ScenarioSelectionTests(unittest.TestCase):
    def test_target_is_only_a_construction_hint_and_duplicates_are_removed(self):
        plans = [{
            "index": i, "task_id": "Q", "branch_round": 2,
            "target_scenario": scenario,
            "scenario_plan": {"fault_atoms": [{"kind": "fabricated_claim"}]},
        } for i, scenario in enumerate(("II1", "I2"))]
        journal = {
            "status": "single_turn_planned",
            "episode": {"trajectory": [{
                "attempt": 2, "action": "delegate_task",
                "params": {"tasks": [{"task_instruction": "Verify the disputed date using the source.",
                                     "context": "The returned date conflicts with the summary.",
                                     "model": "model_1", "tools": ["GoogleSearchAction"]}]},
            }]},
            "private_audit": {
                "observable_issue_snapshots": [{
                    "decision_round": 2, "issues": [{
                        "task_id": "M1", "reported_round": 1,
                        "kind": "intra_report_conflict",
                        "evidence": "Result contradicts Summary",
                    }],
                }],
                "runtime": {"detected_conflicts": []},
                "parallel_batches_verified": True,
                "evidence_plan": [{"evidence_requests": [{
                    "operation": "verify_conflicting_evidence",
                    "target_fields": ["date_a"],
                }]}],
            },
        }
        selected, rows, stats = select_single_turn_candidates(
            plans, [journal, journal], target_main_turns=2,
            max_selected_per_round=None, seed=17,
        )
        self.assertEqual(selected, {0})
        self.assertEqual(rows[0]["realized_scenario"], "I2")
        self.assertTrue(rows[0]["cross_target_realization"])
        self.assertEqual(rows[1]["selection_reason"],
                         "duplicate_public_issue_and_action")
        self.assertEqual(stats["selected_scenarios"], {"I2": 1})
        self.assertEqual(rows[0]["delegated_tools"], ["GoogleSearchAction"])
        self.assertEqual(stats["execution_coverage"]["eligible_decisions_by_tool"],
                         {"GoogleSearchAction": 1})
        self.assertEqual(stats["execution_coverage"]["initial_selected_decisions_by_tool"],
                         {"GoogleSearchAction": 1})

    def test_publication_reports_scenarios_and_preserves_prefix(self):
        scene, reports, clean = canonical_sample(0)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            paths = [root / n for n in ("scene.jsonl", "report.jsonl", "clean.jsonl")]
            paths[0].write_text(json.dumps(scene) + "\n")
            paths[1].write_text("".join(json.dumps(r) + "\n" for r in reports))
            paths[2].write_text(json.dumps(clean) + "\n")
            out = root / "out"
            summary = generate_interventions(
                scenes_path=paths[0], reports_path=paths[1],
                canonical_episodes_path=paths[2], output_dir=out,
                max_scenes=1, branches_per_scene=1,
                atomic_fault_kinds=["no_result", "result_summary_conflict"],
                max_candidates_per_round=2, max_distractors_per_fault=1,
                target_main_turns=2, workers=1, no_progress=True, diagnostics=True,
            )
            self.assertEqual(summary["selection_strategy"], "scenario_first")
            # Never replace observable screening reasons with the legacy
            # multi-round "not_execution_recovered" label.
            selection = [
                json.loads(line) for line in
                (out / "private/diagnostics/candidate_selection.jsonl").read_text().splitlines()
            ]
            self.assertTrue(selection)
            self.assertEqual(
                sum(summary["candidate_screening_outcomes"].values()),
                len(selection),
            )
            self.assertEqual(
                sum(summary["target_realization_distribution"].values()),
                len(selection),
            )
            self.assertEqual(
                sum(summary["no_public_witness_by_fault_kind"].values()),
                summary["candidate_screening_outcomes"].get(
                    "no_public_witness", 0
                ),
            )
            self.assertEqual(
                sum(summary["budget_reserve_by_scenario"].values()),
                summary["candidate_screening_outcomes"].get(
                    "budget_reserve", 0
                ),
            )
            self.assertTrue(all(
                row["selection_reason"] not in {
                    "not_execution_recovered", "language_review_primary",
                }
                and "language_review_selection_reason" in row
                for row in selection
            ))
            self.assertEqual(sum(summary["published_scenario_types"].values()),
                             summary["single_turn_accepted"])
            self.assertEqual(sum(summary["published_scenario_families"].values()),
                             summary["single_turn_accepted"])
            self.assertEqual(
                summary["published_single_turn_trusted_prior_history"],
                {"preserved": summary["single_turn_accepted"]},
            )
            public = (out / "main_turns.jsonl").read_text()
            self.assertNotIn('"fault_kind"', public)
            self.assertNotIn('"target_scenario"', public)


# Trusted Main Clean References are mandatory for every Untrusted scenario.
class Stage3MandatoryTests(unittest.TestCase):
    def test_yaml_omits_or_nulls_clean_reference(self):
        source = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
        with TemporaryDirectory() as temp:
            config = Path(temp) / "stage4.yaml"
            for invalid in ("omitted", "null"):
                data = dict(source)
                data["input"] = dict(source["input"])
                if invalid == "omitted":
                    data["input"].pop("canonical_dir")
                else:
                    data["input"]["canonical_dir"] = None
                config.write_text(yaml.safe_dump(data), encoding="utf-8")
                with self.assertRaisesRegex(
                    ValueError, "untrusted_path_must_be_nonempty",
                ):
                    load_config(config)

    def test_direct_runner_requires_trusted_episode_file(self):
        with TemporaryDirectory() as temp:
            base = Path(temp)
            scenes, reports = base / "scenes.jsonl", base / "reports.jsonl"
            scenes.write_text("", encoding="utf-8")
            reports.write_text("", encoding="utf-8")
            with self.assertRaises(TypeError):
                generate_interventions(
                    scenes_path=scenes, reports_path=reports,
                    output_dir=base / "without-stage3",
                )
            with self.assertRaisesRegex(
                FileNotFoundError,
                "untrusted_missing_inputs: trusted_episodes=",
            ):
                generate_interventions(
                    scenes_path=scenes, reports_path=reports,
                    canonical_episodes_path=base / "not-generated.jsonl",
                    output_dir=base / "missing-stage3",
                )

    def test_recompiler_cannot_publish_template_when_trusted_missing(self):
        scene, reports, clean = canonical_sample(0, "medium")
        with self.assertRaises(TypeError):
            compile_canonical_prefixes(
                [scene], reports, max_rounds=16,
                sub_model="qwen3-8b", model_alias="model_1",
            )
        accepted, checks = compile_canonical_prefixes(
            [scene], reports, max_rounds=16,
            sub_model="qwen3-8b", model_alias="model_1",
            clean_episodes={},
        )
        self.assertFalse(accepted)
        self.assertEqual(checks[0]["cause"],
                         "untrusted_external_clean_reference_missing")
        accepted, checks = compile_canonical_prefixes(
            [scene], reports, max_rounds=16,
            sub_model="qwen3-8b", model_alias="model_1",
            clean_episodes={scene["task_id"]: clean},
        )
        self.assertEqual(checks[0]["status"], "accepted")
        self.assertEqual(accepted[scene["task_id"]], clean)
        for field, retired_version in (
            ("format", "orchestra_o1_main_trajectory.v3"),
            ("evidence_semantics_version", "maestro.evidence_semantics.v1"),
        ):
            for value in (None, retired_version):
                with self.subTest(field=field, value=value):
                    stale = deepcopy(clean)
                    if value is None:
                        stale.pop(field)
                    else:
                        stale[field] = value
                    rejected, reasons = compile_canonical_prefixes(
                        [scene], reports, max_rounds=16,
                        sub_model="qwen3-8b", model_alias="model_1",
                        clean_episodes={scene["task_id"]: stale},
                    )
                    self.assertFalse(rejected)
                    self.assertEqual(reasons[0]["cause"],
                                     "untrusted_current_typed_goal_required")


if __name__ == "__main__":
    unittest.main()


class SharedNativeCandidateTests(unittest.TestCase):
    def test_prefix_excludes_future_and_unaligned_batches(self):
        from environment.evidence_intervention.inspection.history_reports import delivered_prefix
        scene = {"macro_graph": {"reference_waves": [["a"], ["b", "c"], ["d"]]}}
        def action(rnd, reports, instructions):
            return {"action": "delegate_task", "attempt": rnd,
                    "result": {"subtask_results": reports},
                    "params": {"tasks": [{"task_instruction": x} for x in instructions]}}
        a = {"task_instruction": "reported text", "finish_result": {"status": "done"}}
        episode = {"trajectory": [action(1, [a], ["issued text"]),
                                 action(2, [a, a], ["only one assignment"]),
                                 action(3, [a], ["future text"]),
                                 action(0, [a], ["invalid round"])]}
        before = deepcopy(episode)
        result = delivered_prefix(scene, episode, before_round=3)
        self.assertEqual(set(result), {"a"})
        self.assertEqual(result["a"]["task_instruction"], "issued text")
        self.assertEqual(episode, before)

    def test_native_multirow_parent_distractors_are_publicly_bound(self):
        from environment.task_construction.execution.program_ir import Relation
        from environment.evidence_intervention.runtime.faults import (
            _parent_report_fault_payload, run_attempt, Fault,
        )
        from environment.evidence_intervention.scenario.candidate_exploration import _parent_projection_candidate
        from environment.evidence_intervention.reporting.surface import render_records
        from environment.task_construction.execution.program_ir import relation_rows
        from environment.tests.evidence_intervention.test_joint_evidence import task, report
        fields = ["project_id", "event_year"]
        relation = Relation(tuple(fields), tuple(
            {"values": {"project_id": pid, "event_year": year}, "support": (ref,)}
            for pid, year, ref in [("PRJ-A", 2025, "events:F1"), ("PRJ-B", 2026, "events:F2")]))
        p = task("p", fields)
        q = task("q", fields, ["p"], [{"id": "out", "op": "project",
                                      "inputs": ["p_node"], "fields": fields}])
        q["input_schema"] = {"input_0": fields}
        tasks = {"p": p, "q": q}
        def visible(product, instruction=""):
            return report(render_records(relation_rows(product)), instruction)
        reports = {"p": visible(relation), "q": visible(relation, "Return project_id and event_year.")}
        variants = [_parent_report_fault_payload(relation, [relation], variant_index=i) for i in range(5)]
        self.assertEqual([v["row_index"] for v in variants[:4]], [0, 1, 0, 1])
        self.assertIsNone(variants[-1])
        indices = [i for i, v in enumerate(variants[:-1]) if v["field"] == "event_year"]
        self.assertEqual(len(indices), 2)
        for index in indices:
            product, runtime = run_attempt(q, parents=[relation], sources={},
                fault=Fault("q", "report", atom_kind="fabricated_claim", variant_index=index))
            self.assertEqual(relation_rows(product), relation_rows(relation))
            self.assertTrue(_parent_projection_candidate(q, tasks, reports, product, runtime, "II2"))
            self.assertFalse(_parent_projection_candidate(q, tasks, reports, product, runtime, "I3"))
            self.assertFalse(_parent_projection_candidate(q, tasks, {"q": reports["q"]}, product, runtime, "II2"))
            wrong = deepcopy(reports)
            wrong["p"]["finish_result"]["result"] = wrong["p"]["finish_result"]["result"].replace("events:F", "other:F")
            self.assertFalse(_parent_projection_candidate(q, tasks, wrong, product, runtime, "II2"))
