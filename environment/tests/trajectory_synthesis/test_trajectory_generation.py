"""One configured trusted stage wraps two independently reviewed substeps."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import yaml

from environment.authoring.clients import review_clients
from environment.trajectory_synthesis.config import DEFAULT_CONFIG, load_config
from environment.trajectory_synthesis.generate import generate_from_config, synthesize_trajectories


class UnifiedTrustedStageTests(unittest.TestCase):
    def _fixture(self, folder):
        root = Path(folder)
        scenes = root / "scenes.jsonl"
        scenes.write_text('{"task_id":"scene-1"}\n', encoding="utf-8")
        return scenes, root / "canonical"

    def test_single_config_and_separate_context_model_budgets(self):
        cfg = load_config()
        self.assertEqual(DEFAULT_CONFIG.name, "trajectory_synthesis.yaml")
        self.assertEqual(cfg["subagent_workers"], 16)
        self.assertEqual(cfg["main_workers"], 16)
        self.assertEqual(cfg["subagent_author_max_tokens"], 4096)
        self.assertEqual(cfg["subagent_critic_max_tokens"], 4096)
        self.assertEqual(cfg["main_author_max_tokens"], 8192)
        self.assertEqual(cfg["main_critic_max_tokens"], 8192)
        self.assertEqual(cfg["timeout"], 600)
        self.assertEqual(cfg["subagent_temperature"], 0.55)
        self.assertEqual(cfg["main_temperature"], 0.1)
        for prefix in ("subagent", "main"):
            author, critic = review_clients(
                api_base=cfg["api_base"],
                author_model=cfg["author_model"],
                critic_model=cfg["critic_model"],
                api_key_env=cfg["api_key_env"],
                temperature=cfg[prefix + "_temperature"],
                author_max_tokens=cfg[prefix + "_author_max_tokens"],
                critic_max_tokens=cfg[prefix + "_critic_max_tokens"],
                timeout=cfg["timeout"],
                author_enable_thinking=cfg[prefix + "_author_enable_thinking"],
                critic_enable_thinking=cfg[prefix + "_critic_enable_thinking"],
            )
            self.assertEqual(author.temperature, cfg[prefix + "_temperature"])
            self.assertEqual(critic.temperature, 0.0)
            self.assertIs(author.enable_thinking, prefix == "main")
            self.assertIs(critic.enable_thinking, prefix == "main")
            self.assertEqual(author.max_tokens,
                             cfg[prefix + "_author_max_tokens"])
            self.assertEqual(critic.max_tokens,
                             cfg[prefix + "_critic_max_tokens"])

    def test_subagent_precedes_main_and_uses_exact_reviewed_handoff(self):
        with TemporaryDirectory() as temp:
            scenes, output = self._fixture(temp)
            events = []

            def report(**kwargs):
                events.append("subagent")
                self.assertEqual(kwargs["scenes_path"], scenes.resolve())
                self.assertEqual(kwargs["output_dir"], output.resolve() / "subagent")
                self.assertEqual(kwargs["max_scenes"], 2)
                self.assertIs(kwargs["strict_replay"], True)
                self.assertIs(kwargs["reporting_options"]["overwrite"], False)
                self.assertEqual(kwargs["reporting_options"]["workers"], 16)
                for client in kwargs["clients"]:
                    self.assertIs(client.enable_thinking, False)
                    self.assertEqual(client.max_tokens, 4096)
                return {"status": "partial", "accepted_scenes": 1}

            def main(**kwargs):
                events.append("main")
                self.assertEqual(kwargs["scenes_path"], scenes.resolve())
                self.assertEqual(
                    kwargs["reports_path"],
                    output.resolve() / "subagent" / "subtasks.jsonl",
                )
                self.assertEqual(kwargs["output_dir"], output.resolve() / "main")
                self.assertNotIn("freeze_dispatch", kwargs)
                self.assertNotIn("public_goal_resolution", kwargs)
                self.assertIs(kwargs["overwrite"], False)
                self.assertEqual(kwargs["workers"], 16)
                self.assertEqual(kwargs["max_attempts"], 16)
                self.assertIsNotNone(kwargs["author"])
                self.assertIsNotNone(kwargs["critic"])
                for role in ("author", "critic"):
                    self.assertIs(kwargs[role].enable_thinking, True)
                    self.assertEqual(kwargs[role].max_tokens, 8192)
                return {"status": "done", "accepted_scenes": 1}

            with patch(
                "environment.trajectory_synthesis.generate.generate_subagent_reports",
                side_effect=report,
            ), patch(
                "environment.trajectory_synthesis.generate.generate_turns",
                side_effect=main,
            ), patch(
                "environment.trajectory_synthesis.generate.publish_thinking",
                return_value={"constructed": 1},
            ) as thinking:
                summary = generate_from_config(
                    scenes_path=scenes, output_dir=output, max_scenes=2,
                )
            thinking.assert_called_once_with(scenes.resolve(), output.resolve() / "subagent/subtasks.jsonl",
                                             output.resolve() / "main")
            self.assertEqual(summary["thinking"], {"constructed": 1})
            self.assertEqual(events, ["subagent", "main"])
            self.assertEqual(summary["status"], "partial")
            self.assertEqual(summary["subagent_accepted_scenes"], 1)
            self.assertEqual(summary["main_accepted_scenes"], 1)
            self.assertEqual(
                summary["accepted_scenes"],
                str(output.resolve() / "main" / "accepted_scenes.jsonl"),
            )
            saved = json.loads((output / "summary.json").read_text())
            self.assertEqual(saved, summary)

    def test_subagent_rejection_fails_closed_without_main_stage(self):
        with TemporaryDirectory() as temp:
            scenes, output = self._fixture(temp)
            with patch(
                "environment.trajectory_synthesis.generate.generate_subagent_reports",
                return_value={"status": "failed", "accepted_scenes": 0},
            ), patch(
                "environment.trajectory_synthesis.generate.generate_turns"
            ) as main:
                summary = generate_from_config(
                    scenes_path=scenes, output_dir=output,
                )
            self.assertEqual(summary["status"], "failed")
            self.assertEqual(summary["reason"], "no_reviewed_subagent_scenes")
            self.assertFalse((output / "main").exists())
            main.assert_not_called()

    def test_unified_yaml_rejects_legacy_duplicate_paths_and_flags(self):
        with TemporaryDirectory() as temp:
            dst = Path(temp) / "invalid.yaml"
            original = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
            for group, name, value in (
                ("input", "reports", "stage2/subtasks.jsonl"),
                ("generation", "overwrite", False),
                ("subagent", "source_subtasks", "old-oracle.jsonl"),
                ("main", "freeze_dispatch", False),
            ):
                with self.subTest(group=group, name=name):
                    invalid = deepcopy(original)
                    invalid[group][name] = value
                    dst.write_text(yaml.safe_dump(invalid), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "unknown_or_invalid"):
                        load_config(dst)

    def test_production_turn_api_has_no_historical_policy_flags(self):
        from inspect import signature
        from environment.trajectory_synthesis.main import generate_turns as runner
        from environment.trajectory_synthesis.main.generate_turns import generate_turns
        from environment.trajectory_synthesis.main.trajectory_builder import build_canonical_episode
        self.assertFalse(hasattr(runner, "generate_historical_turns"))
        self.assertFalse(hasattr(runner, "_generate_turns"))
        for function in (generate_turns, build_canonical_episode):
            for flag in ("public_goal_resolution", "evidence_semantics_version", "freeze_dispatch"):
                self.assertNotIn(flag, signature(function).parameters)
        episode, turns, audit, status = build_canonical_episode({}, [])
        self.assertEqual((episode, turns, audit), (None, [], []))
        self.assertEqual(status["cause"], "canonical_typed_goal_required")

    def test_unrecognized_trusted_override_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "trusted_unknown_override"):
            generate_from_config(fallback_enabled=True)


if __name__ == "__main__":
    unittest.main()
