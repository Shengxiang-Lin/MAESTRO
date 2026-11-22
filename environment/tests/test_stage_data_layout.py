"""Canonical Stage1–4 paths and single-fault public CLI contracts."""
from __future__ import annotations

from pathlib import Path
from inspect import signature
from unittest import TestCase
from unittest.mock import patch

from environment.__main__ import main
from environment.config import DEFAULT_CONFIG as QUESTIONS, load_config as load_questions
from environment.trusted.subagent.config import (
    DEFAULT_CONFIG as REPORTS,
    load_config as load_subtasks,
    load_reporting_config,
)
from environment.trusted.main.config import (
    DEFAULT_CONFIG as MAIN, load_config as load_main,
)
from environment.untrusted.config import (
    DEFAULT_CONFIG as UNTRUSTED, load_config as load_untrusted,
    generate_from_config as generate_untrusted_from_config,
)


class CanonicalStagePathsTests(TestCase):
    def test_one_trusted_yaml_drives_clean_subagent_and_main(self):
        stage1 = load_questions(QUESTIONS)
        subtask = load_subtasks(REPORTS)
        reports = load_reporting_config(REPORTS)
        main = load_main(MAIN)
        untrusted = load_untrusted(UNTRUSTED)
        root = Path(__file__).resolve().parents[1] / "data"
        batch = root / "batches" / "candidate_500"
        self.assertEqual(QUESTIONS.name, "questions.yaml")
        self.assertEqual(REPORTS.name, "trusted.yaml")
        self.assertEqual(MAIN, REPORTS)
        self.assertEqual(UNTRUSTED.name, "untrusted.yaml")
        self.assertEqual(stage1["generation"]["target"], 500)
        self.assertGreaterEqual(stage1["input"]["max_records"], 500)
        self.assertEqual(stage1["generation"]["output_dir"],
                         "environment/data/batches/candidate_500/stage1")
        trusted = batch / "trusted"
        self.assertEqual(subtask["output_dir"], trusted / "subagent" / "oracle")
        self.assertEqual(reports["output_dir"], trusted / "subagent")
        self.assertEqual(
            reports["source_subtasks"], subtask["output_dir"] / "subtasks.jsonl"
        )
        scenes = batch / "stage1" / "questions" / "scenes.jsonl"
        self.assertEqual(subtask["scenes_path"], scenes)
        self.assertEqual(main["scenes_path"], scenes)
        self.assertEqual(main["reports_path"], reports["output_dir"] / "subtasks.jsonl")
        self.assertEqual(main["output_dir"], trusted / "main")
        self.assertEqual(untrusted["scenes_path"],
                         main["output_dir"] / "accepted_scenes.jsonl")
        self.assertEqual(untrusted["reports_path"], main["reports_path"])
        self.assertEqual(untrusted["clean_episodes_path"],
                         main["output_dir"] / "episodes.jsonl")
        self.assertEqual(untrusted["output_dir"], batch / "untrusted")
        self.assertEqual(reports["max_scenes"], subtask["max_records"])
        self.assertGreaterEqual(main["max_scenes"], untrusted["max_scenes"])
        self.assertEqual(untrusted["max_scenes"], 500)
        self.assertEqual(untrusted["target_main_turns"], 2000)
        self.assertIsNone(untrusted["branches_per_scene"])
        self.assertEqual(untrusted["round_sampling_strategy"], "chronological")
        self.assertNotIn("decision_unit", untrusted)
        self.assertNotIn("max_post_fork_rounds", untrusted)
        self.assertNotIn("freeze_dispatch", main)
        self.assertEqual(untrusted["mode"], "llm")

    def test_stage4_yaml_adapter_matches_runner_signature(self):
        """Canonical Stage-4 YAML must match the maintained runner API.

        Mock only the runner execution, not the config loader, so this
        catches stale translated options before expensive 4A enumeration.
        """
        from environment.untrusted.generate_turns import (
            generate_turns,
        )

        def check_call(**kwargs):
            signature(generate_turns).bind(**kwargs)
            self.assertEqual(kwargs["main_mode"], "template")
            self.assertEqual(kwargs["report_mode"], "template")
            self.assertNotIn("scenario_mode", kwargs)
            self.assertNotIn("candidate_strategy", kwargs)
            return {"validated": True}

        for config in (UNTRUSTED,):
            with self.subTest(config=config.name):
                with patch(
                    "environment.untrusted.generate_turns.generate_turns",
                    side_effect=check_call,
                ) as runner:
                    summary = generate_untrusted_from_config(
                        config, mode="template", workers=1,
                    )
                self.assertEqual(summary, {"validated": True})
                runner.assert_called_once()

    def test_trusted_public_cli_routes_to_unified_runner(self):
        with patch(
            "environment.__main__.generate_trusted_from_config",
            return_value={"status": "done"},
        ) as generate:
            result = main([
                "generate-trusted",
                "--config", str(MAIN), "--max-scenes", "12",
                "--output-dir", "environment/data/pilots/trusted",
            ])
        self.assertEqual(result, 0)
        self.assertEqual(generate.call_args.kwargs["max_scenes"], 12)
        self.assertEqual(
            generate.call_args.kwargs["output_dir"],
            Path("environment/data/pilots/trusted"),
        )

    def test_batched_evidence_is_private_not_in_public_sft(self):
        from environment.untrusted.inspection.visible_claim_state import (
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
