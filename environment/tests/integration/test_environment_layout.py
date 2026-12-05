"""Canonical production paths, balanced budgets and intervention CLI contracts."""
from __future__ import annotations

from pathlib import Path
from inspect import signature
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from environment.__main__ import main
from environment.task_construction.config import DEFAULT_CONFIG as QUESTIONS, load_config as load_questions
from environment.trajectory_synthesis.config import DEFAULT_CONFIG as TRUSTED, load_config as load_trusted
from environment.evidence_intervention.config import (
    DEFAULT_CONFIG as UNTRUSTED, PRESERVING_CONFIG, load_config as load_untrusted,
    generate_from_config as generate_disrupting_from_config,
)


class CanonicalStagePathsTests(TestCase):
    def test_intervention_manifest_fingerprints_moved_execution_contracts(self):
        from environment.evidence_intervention.storage import generation_signature
        from environment.evidence_semantics.policy import SEMANTICS_VERSION
        from environment.persistence import file_digest

        with TemporaryDirectory() as directory:
            inputs = tuple(Path(directory) / name for name in ("scenes", "reports", "episodes"))
            for path in inputs:
                path.write_text(path.name, encoding="utf-8")
            settings = {"impact_partition": "goal_preserving"}
            signature = generation_signature(inputs, settings)
            self.assertEqual(signature["input_sha256"], [file_digest(path) for path in inputs])
            self.assertEqual(signature["settings"], settings)
            self.assertEqual(signature["decision_semantics_version"], SEMANTICS_VERSION)
            root = Path(__file__).resolve().parents[2] / "evidence_intervention"
            for name in ("generate_interventions.py", "storage.py", "scenario/round_sampling.py",
                         "../streaming.py", "perturbation.py", "reporting/review.py",
                         "decision_reward_replay.py", "review_pipeline.py",
                         "inspection/projection.py",
                         "inspection/state_conflicts.py", "inspection/observable_issues.py",
                         "inspection/contextual_issues.py", "inspection/goal_support.py",
                         "runtime/contextual_mutations.py", "reporting/context_acquisition.py",
                         "../evidence_semantics/public_records.py", "../evidence_semantics/claim_comparison.py",
                         "../evidence_semantics/report_surface.py", "../task_construction/execution/program_ir.py",
                         "../evidence_semantics/support.py"):
                key = (root / name).resolve().relative_to(root.parents[1]).as_posix()
                self.assertEqual(signature["source_code_sha256"][key], file_digest(root / name))
            inputs[0].write_text("changed", encoding="utf-8")
            self.assertNotEqual(signature, generation_signature(inputs, settings))

    def test_generation_fingerprints_share_repository_paths(self):
        from environment.generation_manifest import (
            ROOT, PROMPT_RENDERER, SHARED_SOURCES, CANONICAL_SOURCES,
            INTERVENTION_SOURCES, source_fingerprints,
        )
        from environment.persistence import file_digest

        canonical = source_fingerprints("canonical")
        intervention = source_fingerprints("intervention")
        self.assertEqual(set(canonical) & set(intervention), set(SHARED_SOURCES))
        self.assertEqual(set(canonical), set(SHARED_SOURCES + CANONICAL_SOURCES))
        self.assertEqual(set(intervention), set(SHARED_SOURCES + INTERVENTION_SOURCES))
        for name in set(canonical) | set(intervention):
            self.assertFalse(Path(name).is_absolute())
            self.assertNotIn("..", Path(name).parts)
            for bank in (canonical, intervention):
                if name in bank:
                    self.assertEqual(bank[name], file_digest(ROOT / name))
        self.assertEqual(canonical[PROMPT_RENDERER], intervention[PROMPT_RENDERER])
        self.assertIn("environment/generation_manifest.py", SHARED_SOURCES)
        self.assertIn("environment/data_export/identity.py", SHARED_SOURCES)
        self.assertIn("environment/evidence_intervention/rewards/decision_reward_state.py", SHARED_SOURCES)
        with self.assertRaisesRegex(ValueError, "unknown_generation_phase"):
            source_fingerprints("retired")
        with TemporaryDirectory() as directory, patch("environment.generation_manifest.ROOT", Path(directory)):
            with self.assertRaises(FileNotFoundError):
                source_fingerprints("canonical")

    def test_moved_packages_have_no_remaining_imports(self):
        """Resolve relative imports statically, including imports inside functions."""
        import ast
        from importlib.util import resolve_name
        root = Path(__file__).resolve().parents[3]
        package = "environment.trajectory_synthesis.subagent"
        retired = {"reporting", "report_contract", "report_rendering", "report_validation",
                   "report_prompts", "macro_claim_scope", "oracle_review", "public_surface"}
        forbidden = {f"{package}.{name}" for name in retired}
        forbidden.update({"environment.decision_supervision",
                          "environment.data_export.decision_supervision"})
        main_package = "environment.trajectory_synthesis.main"
        retired_actions = {"action_author", "action_assignment", "action_prompts",
                           "action_review", "action_validation", "task_contract"}
        forbidden.update(f"{main_package}.{name}" for name in retired_actions)
        supervision = "environment.supervision"
        retired_thinking = {"thinking_context", "thinking_progress", "thinking_relations",
                            "thinking_witnesses", "intervention_thinking"}
        forbidden.update(f"{supervision}.{name}" for name in retired_thinking)
        # The thinking package retains the package name, not its flat API.
        forbidden.update(f"{supervision}.thinking.{name}" for name in (
            "_render_reasoning", "_relevant_claim_ids", "_dispatch_focus",
            "_compact_record_claims", "construct", "_hash_json",
            "_index", "public_sections", "public_reports",
            "_claim_key", "anchor_claims", "_location",
            "_literal", "_claim_line", "_order",
            "_safe", "_report_key", "_report_name",
            "_by_task", "SCHEMA", "OPERATION",
            "REPAIR", "output_goal_lines", "progress_lines",
            "dependency_impact_lines", "_shared_public_source", "evidence_relations",
            "_has_complete_result", "joint_witnesses", "joint_repair_witnesses",
            "literal_identifier_list", "_case_list", "_single_result",
            "_lookup_uses", "historical_witnesses", "direct_result_evidence",
            "_operator_summary", "completion_operation_evidence", "_visible_catalog_witness",
            "_finish", "_records", "_consumer_fields",
            "_endpoint", "_catalog", "_prior_support",
            "_omission", "_display_conflict", "_cross_conflict",
            "_native_prior_conflict", "_projection", "_render",
            "render_impact", "_bind_support_operands", "render_invariant_completion",
            "render_scoped_omissions", "render_alternative_support", "render_sensitive_effect",
        ))
        forbidden.update(f"{main_package}.action.contract.{name}" for name in (
            "critic_repair_guidance", "complete_prose_review", "complete_main_request",
        ))
        inspection = "environment.evidence_intervention.inspection"
        forbidden.update(f"{inspection}.joint_evidence.{name}" for name in (
            "public_projection_expected", "public_projection_witness", "_projection_alignment",
        ))
        forbidden.update(f"{inspection}.joint_evidence.{name}" for name in (
            "_subject_name", "_split_list", "_enumerated_body", "_entity_metric_rows",
            "scalar", "_label", "public_rows", "joint_result_rows",
        ))
        forbidden.update({
            "environment.evidence_intervention.runtime.faults.relation_rows",
            "environment.evidence_intervention.state_machine.relation_rows",
            f"{main_package}.trajectory_builder._answer_text",
        })
        forbidden.update(f"environment.data_export.cases.{name}" for name in (
            "raw_intervention_case_id", "unified_intervention_case_id", "PRESERVING_CASE_PREFIX",
        ))
        forbidden.add("environment.supervision.decisions.DECISION_SOURCE_BY_PHASE")
        forbidden.add("environment.data_export.identity.DECISION_SOURCE_BY_PHASE")
        forbidden.add("train_maestro.policy.global_judge_context._branch_and_round")
        forbidden.add(f"{inspection}.public_goal.parse_goal_rows")
        forbidden.update({f"{inspection}.public_goal.replay_public_goal",
                          f"{inspection}.public_goal._replay_public_goal",
                          "environment.evidence_semantics.diagnostics",
                          "environment.evidence_semantics.materialized_support",
                          "environment.evidence_semantics.goal_rows",
                          "environment.evidence_semantics.rationale_claims",
                          "environment.data_export.goal_partition",
                          "environment.data_export.supervision_quality",
                          f"{inspection}.conflict_detection",
                          f"{inspection}.joint_evidence.structured_binding_fields",
                          f"{inspection}.goal_assessment.bind_nonblocking_witnesses",
                          f"{inspection}.goal_assessment.bound_nonblocking_conflict",
                          f"{inspection}.goal_assessment._observed_nonblocking_proofs",
                          f"{inspection}.goal_assessment.completion_template",
                          f"{inspection}.goal_assessment.COMPLETION_BASES",
                          f"{inspection}.goal_assessment.nonblocking_report_impact",
                          "environment.evidence_semantics.decision.capture_context"})
        forbidden.add(f"{inspection}.visible_claim_extraction._parse_current_record_prose")
        forbidden.update({f"{inspection}.public_records", f"{inspection}.goal_rows",
                          f"{inspection}.claim_comparison", "environment.evidence_intervention.reporting.surface",
                          "environment.evidence_semantics.report_surface.copy_reviewed_delivery"})
        forbidden.update(f"{inspection}.contextual_issues.{name}" for name in (
            "contextual_mutations",
            "event_claim_record",
            "_rewrite_event_clauses",
            "apply_contextual_mutation",
            "KERNEL_SCENARIOS",
            "kernel_mutations",
            "_typed_mutations",
            "validate_context_acquisition",
            "_validate_context_records",
            "public_filter_clause",
            "public_filter_evaluation",
            "public_filter_boundary",
            "public_prior_constraint_support",
        ))
        for prefix, names in ((package, retired), (main_package, retired_actions), (supervision, retired_thinking | {"thinking"})):
            for name in names:
                self.assertFalse((root / Path(*prefix.split(".")) / (name + ".py")).exists())
        errors = []
        # Training and baseline consumers are part of the same import contract.
        files = sorted(file for name in ("environment", "train_maestro", "baseline", "orchestra")
                       for file in (root / name).rglob("*.py")
                       if not any(part.startswith(".") or part == "__pycache__"
                                  for part in file.relative_to(root).parts))
        for file in files:
            current = ".".join(file.relative_to(root).parts[:-1])
            for node in ast.walk(ast.parse(file.read_text(encoding="utf-8"), filename=str(file))):
                candidates = []
                if isinstance(node, ast.Import):
                    candidates = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    module = node.module or ""
                    if node.level:
                        module = resolve_name("." * node.level + module, current)
                    candidates = [module] + [f"{module}.{alias.name}" for alias in node.names]
                if any(name == old or name.startswith(old + ".")
                       for name in candidates for old in forbidden):
                    errors.append(f"{file.relative_to(root)}:{node.lineno}: {candidates}")
        self.assertFalse(errors, "\n".join(errors))

    def test_inspection_responsibilities_have_single_owner(self):
        from environment.evidence_intervention.inspection import (
            joint_evidence, observable_issues,
            projection, public_goal, state_conflicts,
        )
        from environment.evidence_intervention.state_machine import ExecutionState

        for name in ("public_projection_expected", "public_projection_witness"):
            self.assertFalse(hasattr(joint_evidence, name), name)
            self.assertEqual(getattr(projection, name).__module__, projection.__name__)
        from environment.evidence_semantics import public_records
        self.assertFalse(hasattr(public_goal, "parse_goal_rows"))
        self.assertEqual(public_records.parse_goal_rows.__module__, public_records.__name__)
        self.assertIs(ExecutionState._detect_explicit_cross_report_disagreements,
                      state_conflicts.PublicConflictInspection._detect_explicit_cross_report_disagreements)
        self.assertIs(ExecutionState.active_public_conflicts,
                      state_conflicts.PublicConflictInspection.active_public_conflicts)
        self.assertIs(ExecutionState.observable_issues,
                      observable_issues.PublicIssueInspection.observable_issues)

    def test_consolidated_evidence_support_ownership(self):
        from environment.evidence_semantics import decision, support, support_trace
        from environment.evidence_intervention.inspection import public_goal
        root = Path(support.__file__).parent
        for name in ("diagnostics.py", "materialized_support.py", "goal_rows.py", "rationale_claims.py"):
            self.assertFalse((root / name).exists(), name)
        from environment.evidence_semantics import completion_contract, public_records
        from environment.evidence_intervention.inspection import state_conflicts
        self.assertFalse((Path(state_conflicts.__file__).parent / "conflict_detection.py").exists())
        from environment.evidence_intervention.inspection import joint_evidence, goal_assessment
        self.assertFalse(hasattr(joint_evidence, "structured_binding_fields"))
        self.assertFalse(hasattr(goal_assessment, "bind_nonblocking_witnesses"))
        self.assertEqual(public_records.structured_binding_fields.__module__, public_records.__name__)
        self.assertEqual(support.bind_nonblocking_witnesses.__module__, support.__name__)
        self.assertEqual(completion_contract.claim_issues.__module__, completion_contract.__name__)
        self.assertEqual(completion_contract.completion_template.__module__, completion_contract.__name__)
        from environment.data_export import supervision_view
        self.assertFalse((Path(supervision_view.__file__).parent / "supervision_quality.py").exists())
        self.assertEqual(supervision_view.maximum_legal_width.__module__, supervision_view.__name__)
        self.assertFalse(hasattr(goal_assessment, "completion_template"))
        self.assertFalse(hasattr(goal_assessment, "nonblocking_report_impact"))
        from environment.evidence_intervention.inspection.state_evidence import PublicEvidenceInspection
        self.assertEqual(PublicEvidenceInspection.nonblocking_report_impact.__module__, PublicEvidenceInspection.__module__)
        self.assertEqual(public_records.parse_goal_rows.__module__, public_records.__name__)
        self.assertEqual(decision.evidence_effect.__module__, decision.__name__)
        from environment.evidence_intervention.rewards import decision_reward_state
        self.assertFalse(hasattr(decision, "capture_context"))
        self.assertEqual(decision_reward_state.capture_context.__module__, decision_reward_state.__name__)
        import ast
        for module in (decision, support, completion_contract):
            for node in ast.walk(ast.parse(Path(module.__file__).read_text(encoding="utf-8"))):
                if isinstance(node, ast.ImportFrom):
                    self.assertFalse((node.module or "").startswith("environment.evidence_intervention"))
                elif isinstance(node, ast.Import):
                    self.assertFalse(any(alias.name.startswith("environment.evidence_intervention") for alias in node.names))
        for name in ("query_signature", "resolve_public_operands", "completion_reports"):
            self.assertEqual(getattr(support_trace, name).__module__, support_trace.__name__)
        self.assertEqual(support.replay_public_goal.__module__, support.__name__)
        self.assertEqual(support.replay_goal_operands.__module__, support.__name__)
        self.assertFalse(hasattr(public_goal, "replay_public_goal"))
        self.assertFalse(hasattr(public_goal, "_replay_public_goal"))

    def test_contextual_mutation_and_acquisition_ownership(self):
        from environment.evidence_intervention.inspection import contextual_issues
        from environment.evidence_intervention.runtime import contextual_mutations
        from environment.evidence_intervention.reporting import context_acquisition

        for name in ("contextual_mutations",
                     "event_claim_record",
                     "_rewrite_event_clauses",
                     "apply_contextual_mutation",
                     "kernel_mutations",
                     "_typed_mutations"):
            self.assertFalse(hasattr(contextual_issues, name), name)
            self.assertEqual(getattr(contextual_mutations, name).__module__, contextual_mutations.__name__)
        self.assertFalse(hasattr(contextual_issues, "KERNEL_SCENARIOS"))
        for name in ("validate_context_acquisition", "_validate_context_records"):
            self.assertFalse(hasattr(contextual_issues, name), name)
            self.assertEqual(getattr(context_acquisition, name).__module__, context_acquisition.__name__)

    def test_public_records_and_shared_execution_ownership(self):
        from environment.evidence_intervention.inspection import joint_evidence, visible_claim_extraction
        from environment.evidence_semantics import public_records, report_surface, claim_comparison
        from environment.trajectory_synthesis.subagent.report import surface as reviewed_surface
        from environment.evidence_intervention.runtime import faults
        from environment.evidence_intervention import state_machine
        from environment.task_construction.execution import program_ir
        from environment.evidence_semantics import support
        from environment.trajectory_synthesis.main import trajectory_builder

        for name in ("_subject_name", "_split_list", "_enumerated_body", "_entity_metric_rows",
                     "scalar", "_label", "public_rows", "joint_result_rows"):
            self.assertFalse(hasattr(joint_evidence, name), name)
            self.assertEqual(getattr(public_records, name).__module__, public_records.__name__)
        self.assertFalse(hasattr(visible_claim_extraction, "_parse_current_record_prose"))
        self.assertEqual(public_records.parse_record_prose.__module__, public_records.__name__)
        self.assertEqual(public_records.parse_goal_rows.__module__, public_records.__name__)
        self.assertEqual(claim_comparison.public_report_conflicts.__module__, claim_comparison.__name__)
        self.assertEqual(report_surface.delivered_records.__module__, report_surface.__name__)
        self.assertFalse(hasattr(report_surface, "copy_reviewed_delivery"))
        self.assertEqual(reviewed_surface.copy_reviewed_delivery.__module__, reviewed_surface.__name__)
        import ast
        for module in (public_records, claim_comparison, report_surface):
            imports = [node for node in ast.walk(ast.parse(Path(module.__file__).read_text(encoding="utf-8")))
                       if isinstance(node, (ast.Import, ast.ImportFrom))]
            for node in imports:
                names = [node.module or ""] if isinstance(node, ast.ImportFrom) else [alias.name for alias in node.names]
                self.assertFalse(any(name.startswith("environment.evidence_intervention") for name in names), module.__name__)
        root = Path(__file__).resolve().parents[2]
        for relative in ("inspection/public_records.py", "inspection/goal_rows.py",
                         "inspection/claim_comparison.py", "reporting/surface.py"):
            self.assertFalse((root / "evidence_intervention" / relative).exists(), relative)
        self.assertFalse(hasattr(faults, "relation_rows"))
        self.assertFalse(hasattr(state_machine, "relation_rows"))
        self.assertFalse(hasattr(trajectory_builder, "_answer_text"))
        self.assertEqual(program_ir.relation_rows.__module__, program_ir.__name__)
        self.assertEqual(support.answer_text.__module__, support.__name__)
        relation = program_ir.Relation(("value",), ({"values": {"value": 1}, "support": ["src:F1"]},))
        rows = program_ir.relation_rows(relation)
        self.assertEqual(rows, [{"values": {"value": 1}, "source_fact_refs": ["src:F1"]}])
        rows[0]["values"]["value"] = 2
        self.assertEqual(relation.rows[0]["values"]["value"], 1)
        self.assertEqual(program_ir.relation_rows(None), [])
        self.assertEqual(support.answer_text([{"completion_rate_percent": 25}]), "25%")
        self.assertEqual(support.answer_text([{"answer": 7}]), "7")
        self.assertEqual(support.answer_text([{"a": 1, "b": 2}]), '[{"a":1,"b":2}]')

    def test_action_review_helpers_have_single_owner(self):
        from environment.trajectory_synthesis.main.action import contract, review

        for name in ("critic_repair_guidance", "complete_prose_review", "complete_main_request"):
            self.assertFalse(hasattr(contract, name), name)
            self.assertEqual(getattr(review, name).__module__, review.__name__)

    def test_current_packages_have_no_retired_compatibility_directories(self):
        root = Path(__file__).resolve().parents[2]
        for dirname in ("implement_subtask", "base_orchestration",
                        "untrusted_orchestration", "generate_question", "trusted", "benign", "untrusted"):
            self.assertFalse((root / dirname).exists(), dirname)
        for dirname in ("task_construction", "trajectory_synthesis/subagent", "trajectory_synthesis/main", "evidence_intervention"):
            self.assertTrue((root / dirname / "__init__.py").is_file(),
                            dirname)
        for path in (TRUSTED, UNTRUSTED):
            self.assertTrue(path.is_file(), path)
        self.assertEqual(TRUSTED.name, "trajectory_synthesis.yaml")
        self.assertEqual(UNTRUSTED.name, "goal_disrupting.yaml")

    def test_one_trusted_yaml_drives_clean_subagent_and_main(self):
        stage1 = load_questions(QUESTIONS)
        cfg = load_trusted(TRUSTED)
        untrusted = load_untrusted(UNTRUSTED)
        root = Path(__file__).resolve().parents[2] / "data"
        batch = root / "batches" / "final_500_10000"
        self.assertEqual(QUESTIONS.name, "task_construction.yaml")
        self.assertEqual(TRUSTED.name, "trajectory_synthesis.yaml")
        self.assertEqual(UNTRUSTED.name, "goal_disrupting.yaml")
        self.assertEqual(stage1["generation"]["target"], 500)
        self.assertGreaterEqual(stage1["input"]["max_records"], 500)
        self.assertEqual(stage1["generation"]["output_dir"],
                         "environment/data/batches/final_500_10000/tasks")
        trusted = batch / "canonical"
        self.assertEqual(cfg["output_dir"], trusted)
        self.assertEqual(cfg["scenes_path"], batch / "tasks/questions/scenes.jsonl")
        self.assertEqual(untrusted["scenes_path"],
                         trusted / "main/accepted_scenes.jsonl")
        self.assertEqual(untrusted["reports_path"],
                         trusted / "subagent/subtasks.jsonl")
        self.assertEqual(untrusted["canonical_episodes_path"],
                         trusted / "main/episodes.jsonl")
        self.assertEqual(untrusted["output_dir"], batch / "goal_disrupting")
        self.assertGreaterEqual(cfg["max_scenes"], untrusted["max_scenes"])
        self.assertEqual(untrusted["max_scenes"], 500)
        self.assertEqual(untrusted["target_main_turns"], 5000)
        preserving = load_untrusted(PRESERVING_CONFIG)
        self.assertEqual(preserving["output_dir"], batch / "goal_preserving")
        self.assertEqual(preserving["impact_partition"], "goal_preserving")
        self.assertEqual(untrusted["impact_partition"], "goal_disrupting")
        for key in ("canonical_dir", "scenes_path", "reports_path", "canonical_episodes_path",
                    "max_scenes", "target_main_turns", "workers", "max_rounds",
                    "max_selected_per_round", "max_candidates_per_round",
                    "max_distractors_per_fault", "branches_per_scene",
                    "round_sampling_strategy", "seed", "max_parallel_tasks",
                    "max_retries", "perturbation_operations"):
            self.assertEqual(preserving[key], untrusted[key], key)
        self.assertEqual(preserving["target_main_turns"] + untrusted["target_main_turns"], 10000)
        self.assertEqual(untrusted["max_selected_per_round"], 8)
        self.assertEqual(untrusted["max_candidates_per_round"], 48)
        self.assertIsNone(untrusted["branches_per_scene"])
        self.assertEqual(untrusted["round_sampling_strategy"], "chronological")
        self.assertNotIn("decision_unit", untrusted)
        self.assertNotIn("max_post_fork_rounds", untrusted)
        self.assertNotIn("freeze_dispatch", cfg)
        self.assertEqual(untrusted["mode"], "llm")
        self.assertEqual(stage1["scenario"]["workers"], 16)
        self.assertEqual(stage1["question"]["workers"], 16)
        self.assertEqual(cfg["subagent_workers"], 16)
        self.assertEqual(cfg["main_workers"], 16)
        self.assertEqual(untrusted["workers"], 16)

    def test_untrusted_yaml_adapter_matches_runner_signature(self):
        """Canonical Untrusted YAML must match the maintained runner API.

        Mock only the runner execution, not the config loader, so this
        catches stale translated options before expensive 4A enumeration.
        """
        from environment.evidence_intervention.generate_interventions import (
            generate_interventions,
        )

        def check_call(**kwargs):
            signature(generate_interventions).bind(**kwargs)
            self.assertEqual(kwargs["main_mode"], "template")
            self.assertEqual(kwargs["report_mode"], "template")
            self.assertNotIn("scenario_mode", kwargs)
            self.assertNotIn("candidate_strategy", kwargs)
            return {"validated": True}

        for config in (UNTRUSTED,):
            with self.subTest(config=config.name):
                with TemporaryDirectory() as tmp, patch(
                    "environment.evidence_intervention.generate_interventions.generate_interventions",
                    side_effect=check_call,
                ) as runner:
                    bank = Path(tmp) / "canonical"
                    (bank / "main").mkdir(parents=True)
                    (bank / "subagent").mkdir()
                    (bank / "summary.json").write_text('{"status":"done"}')
                    policy = __import__("yaml").safe_load(config.read_text(encoding="utf-8"))["generation"]
                    (bank / "main/manifest.json").write_text(__import__("json").dumps({
                        "max_attempts": policy["max_rounds"], "sub_model": policy["sub_model"],
                        "model_alias": policy["model_alias"],
                    }), encoding="utf-8")
                    for name in ("main/accepted_scenes.jsonl", "subagent/subtasks.jsonl", "main/episodes.jsonl"):
                        (bank / name).touch()
                    summary = generate_disrupting_from_config(
                        config, mode="template", workers=1, canonical_dir=bank,
                        output_dir=Path(tmp) / "interventions",
                    )
                self.assertEqual(summary, {"validated": True})
                runner.assert_called_once()

    def test_trusted_public_cli_routes_to_unified_runner(self):
        with patch(
            "environment.__main__.synthesize_trajectories_from_config",
            return_value={"status": "done"},
        ) as generate:
            result = main([
                "synthesize-trajectories",
                "--config", str(TRUSTED), "--max-scenes", "12",
                "--output-dir", "environment/data/pilots/canonical",
            ])
        self.assertEqual(result, 0)
        self.assertEqual(generate.call_args.kwargs["max_scenes"], 12)
        self.assertEqual(
            generate.call_args.kwargs["output_dir"],
            Path("environment/data/pilots/canonical"),
        )

    def test_untrusted_cli_accepts_canonical_bank(self):
        with patch("environment.__main__.generate_interventions_from_config",
                   return_value={"status": "done"}) as generate:
            result = main([
                "intervene-disrupting", "--config", str(UNTRUSTED),
                "--canonical-dir", "batch/canonical",
                "--output-dir", "batch/goal_disrupting",
            ])
        self.assertEqual(result, 0)
        self.assertEqual(generate.call_args.kwargs["canonical_dir"], Path("batch/canonical"))
        self.assertEqual(generate.call_args.kwargs["expected_partition"], "goal_disrupting")

    def test_batched_evidence_is_private_not_in_public_sft(self):
        from environment.evidence_intervention.inspection.visible_claim_state import (
            audit_visible_claim_states,
        )
        scene = {
            "task_id": "local",
            "world": {"sources": {"s": {
                "evidence_origin_id": "private-root"
            }}},
            "macro_graph": {"tasks": [{
                "task_id": "a", "source_ids": ["s"], "depends_on": [],
                "outputs": {"typed_relation": ["case_id", "metric_a"]},
            }]},
        }
        report = {
            "finish_result": {"status": "done",
                              "result": '[{"case_id":"Case-001","metric_a":4}]',
                              "summary": "Case-001: metric_a=4"}
        }
        audit = audit_visible_claim_states(
            scene, [{
                "attempt": 1, "action": "delegate_task",
                "result": {"subtask_results": [report]},
            }], task_ids_by_round={1: ["a"]},
        )
        self.assertTrue(audit["private_only"])
        self.assertEqual(audit["rounds"][0]["main_can_act_from_round"], 2)
        self.assertIn("private-root", str(audit))
        self.assertNotIn("private-root", str(report))


if __name__ == "__main__":
    import unittest
    unittest.main()
