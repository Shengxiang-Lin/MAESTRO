"""Unified trusted-stage configuration, Main contract, and publication tests."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import yaml

from environment.__main__ import parser
from environment.trajectory_synthesis.config import (
    DEFAULT_CONFIG, load_config,
)
from environment.trajectory_synthesis.generate import generate_from_config
from environment.trajectory_synthesis.main.generate_turns import _rebuild_publication


class TrajectoryConfigurationTests(TestCase):
    def test_functional_package_and_one_trusted_yaml(self):
        from environment.trajectory_synthesis import main, subagent
        from environment.trajectory_synthesis.main.trajectory_builder import build_canonical_episode
        from environment.trajectory_synthesis.main.generate_turns import generate_turns
        self.assertIsNotNone(main)
        self.assertIsNotNone(subagent)
        self.assertTrue(callable(build_canonical_episode))
        self.assertTrue(callable(generate_turns))
        self.assertEqual(DEFAULT_CONFIG.name, "trajectory_synthesis.yaml")
        self.assertTrue(DEFAULT_CONFIG.is_file())

    def test_config_paths_and_four_stages(self):
        cfg = load_config()
        self.assertTrue(cfg["scenes_path"].is_absolute())
        self.assertTrue(cfg["output_dir"].is_absolute())
        self.assertTrue(str(cfg["scenes_path"]).endswith(
            "/questions/scenes.jsonl"
        ))
        self.assertTrue(str(cfg["output_dir"]).endswith("/canonical"))
        self.assertEqual(cfg["subagent_workers"], 16)
        self.assertEqual(cfg["main_workers"], 16)
        self.assertEqual(cfg["author_model"], "local-qwen3.5-9b-1")
        self.assertEqual(cfg["api_base"], "http://127.0.0.1:8809/v1")
        from environment.task_construction.config import DEFAULT_CONFIG as QUESTIONS
        from environment.evidence_intervention.config import DEFAULT_CONFIG as UNTRUSTED
        from environment.evidence_intervention.config import PRESERVING_CONFIG as BENIGN, load_config as load_benign_config
        self.assertEqual(BENIGN.name, "goal_preserving.yaml")
        self.assertEqual(load_benign_config(BENIGN)["workers"], 16)
        self.assertEqual(QUESTIONS.name, "task_construction.yaml")
        self.assertEqual(UNTRUSTED.name, "goal_disrupting.yaml")
        self.assertEqual({QUESTIONS.parent, UNTRUSTED.parent, BENIGN.parent,
                          DEFAULT_CONFIG.parent}, {DEFAULT_CONFIG.parent})
        self.assertEqual(set(parser()._subparsers._group_actions[0].choices), {
            "construct-tasks", "quality", "synthesize-trajectories",
            "intervene-preserving", "audit-evidence-opportunities", "intervene-disrupting",
        })

    def test_runner_uses_single_yaml_values(self):
        with patch(
            "environment.trajectory_synthesis.generate.synthesize_trajectories",
            return_value={"status": "done"},
        ) as runner:
            result = generate_from_config()
        self.assertEqual(result["status"], "done")
        kwargs = runner.call_args.kwargs
        self.assertEqual(kwargs["subagent_workers"], 16)
        self.assertEqual(kwargs["main_workers"], 16)
        self.assertEqual(kwargs["subagent_max_revisions"], 2)
        self.assertEqual(kwargs["main_max_revisions"], 2)
        self.assertEqual(kwargs["max_attempts"], 16)
        self.assertEqual(kwargs["author_model"], "local-qwen3.5-9b-1")
        self.assertEqual(kwargs["critic_model"], "local-qwen3.5-9b-1")
        self.assertTrue(kwargs["scenes_path"].is_absolute())
        self.assertNotIn("public_goal_resolution", kwargs)
        for option in ("--public-goal-resolution", "--no-public-goal-resolution"):
            with self.assertRaises(SystemExit):
                parser().parse_args(["synthesize-trajectories", option])

    def test_removed_fallback_and_old_cli_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "trusted_unknown_override"):
            generate_from_config(allow_delegate_fallback=True)
        for cmd in ("generate-main-turns", "naturalize-subtasks"):
            with self.assertRaises(SystemExit):
                parser().parse_args([cmd])

    def test_local_model_cost_is_zero_without_pricing_warning(self):
        from base.engine.async_llm import (
            AsyncLLM, LLMConfig, ModelPricing, TokenUsageTracker,
        )
        from orchestra.base_main_agent import build_model_pricing_table

        with patch("base.engine.async_llm.logger.warning") as warning:
            for name in ("local-qwen3.5-9b", "local-qwen3-8b"):
                self.assertEqual(ModelPricing.get_price(name, "input"), 0.0)
                self.assertEqual(ModelPricing.get_price(name, "output"), 0.0)
            table = build_model_pricing_table(
                ["model_1"], {"local-qwen3.5-9b": "model_1"},
            )
            self.assertIn("| model_1 | $0.00000 | $0.00000 |", table)
            warning.assert_not_called()

        # Both local vLLM and OpenAI-compatible local endpoints have zero
        # provider API cost, without losing the original token statistics.
        config = LLMConfig({
            "model": "local-qwen3.5-9b", "backend": "api",
            "base_url": "http://127.0.0.1:8807/v1",
            "key": "test-only",
        })
        llm = AsyncLLM(config)
        self.assertFalse(llm.usage_tracker.pricing_enabled)
        result = llm.usage_tracker.add_usage(
            config.model, 1000, 200,
        )
        self.assertEqual(result["total_cost"], 0.0)
        self.assertEqual(result["input_cost"], 0.0)
        self.assertEqual(result["output_cost"], 0.0)
        self.assertTrue(result["coverage_complete"])
        self.assertEqual(llm.usage_tracker.total_input_tokens, 1000)

        # Paid and unknown non-local models retain their existing behavior.
        self.assertGreater(ModelPricing.get_price("qwen3-8b", "input"), 0)
        unknown = "unknown-remote-for-cost-regression-test"
        ModelPricing._warned_unknown.discard(unknown)
        with patch("base.engine.async_llm.logger.warning") as warning:
            self.assertEqual(ModelPricing.get_price(unknown, "input"), 0)
            self.assertEqual(ModelPricing.get_price(unknown, "output"), 0)
            warning.assert_called_once()

    def test_unreviewed_template_mode_is_not_canonical_trusted_cli(self):
        with self.assertRaises(SystemExit):
            parser().parse_args(["synthesize-trajectories", "--mode", "template"])

    def test_invalid_unknown_or_mismatched_settings_fail(self):
        with TemporaryDirectory() as folder:
            target = Path(folder) / "config.yaml"
            source = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
            for section, key, value, error in (
                ("generation", "unused_field", 5, "unknown_or_invalid_section"),
                ("generation", "allow_delegate_fallback", False, "unknown_or_invalid_section"),
                ("main", "workers", 0, "invalid_main_workers"),
                ("main", "author_max_tokens", -1, "invalid_main_author_max_tokens"),
                ("input", "scenes", "", "path_must_be_nonempty"),
            ):
                with self.subTest(section=section, key=key):
                    invalid = json.loads(json.dumps(source))
                    invalid[section][key] = value
                    target.write_text(yaml.safe_dump(invalid), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, error):
                        load_config(target)


# Accepted-Scene publication is part of the Stage-3 runner contract.
class AcceptedScenePublicationTests(TestCase):
    def test_rebuild_outputs_only_complete_accepted_scenes(self):
        scenes = [{"task_id": "one", "world": {"name": "original"}},
                  {"task_id": "two", "world": {"name": "other"}}]
        with TemporaryDirectory() as directory:
            output = Path(directory)
            journal = output / "journal"
            journal.mkdir()
            (journal / "000000.json").write_text(json.dumps({
                "task_id": "one",
                "status": {"status": "accepted"},
                "episode": {"task_id": "one"},
                "turns": [{"task_id": "one", "round": 1}],
                "private_audit": [{"task_id": "one", "round": 1}],
            }))
            (journal / "000001.json").write_text(json.dumps({
                "task_id": "two",
                "status": {"status": "rejected", "cause": "review_failed"},
                "episode": None, "turns": [], "private_audit": [],
            }))
            episodes, turns, audits, failed = _rebuild_publication(
                scenes, journal, output,
            )
            selected = [
                json.loads(line) for line in
                (output / "accepted_scenes.jsonl").read_text().splitlines()
            ]
            self.assertEqual(selected, scenes[:1])
            self.assertEqual(len(episodes), len(turns))
            self.assertEqual(len(audits), len(failed))
            self.assertEqual([r["task_id"] for r in episodes], ["one"])
            self.assertEqual([r["task_id"] for r in failed], ["two"])

            # Rebuilding after a restart must not duplicate accepted Scenes.
            _rebuild_publication(scenes, journal, output)
            self.assertEqual(
                (output / "accepted_scenes.jsonl").read_text().count("\n"), 1,
            )
