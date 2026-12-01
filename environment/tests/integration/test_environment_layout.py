"""Canonical Stage1–4 paths and single-fault public CLI contracts."""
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
    DEFAULT_CONFIG as UNTRUSTED, load_config as load_untrusted,
    generate_from_config as generate_disrupting_from_config,
)


class CanonicalStagePathsTests(TestCase):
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
        self.assertEqual(untrusted["target_main_turns"], 10000)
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
                    paths = {name: Path(tmp) / (name + ".jsonl") for name in
                             ("scenes_path", "reports_path", "canonical_episodes_path")}
                    for path in paths.values():
                        path.touch()
                    summary = generate_disrupting_from_config(
                        config, mode="template", workers=1, **paths,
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

    def test_untrusted_cli_accepts_explicit_matching_clean_episodes(self):
        with patch("environment.__main__.generate_disrupting_from_config",
                   return_value={"status": "done"}) as generate:
            result = main([
                "intervene-disrupting", "--config", str(UNTRUSTED),
                "--scenes", "batch/canonical/main/accepted_scenes.jsonl",
                "--reports", "batch/canonical/subagent/subtasks.jsonl",
                "--canonical-episodes", "batch/canonical/main/episodes.jsonl",
                "--output-dir", "batch/goal_disrupting",
            ])
        self.assertEqual(result, 0)
        self.assertEqual(generate.call_args.kwargs["canonical_episodes_path"],
                         Path("batch/canonical/main/episodes.jsonl"))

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
