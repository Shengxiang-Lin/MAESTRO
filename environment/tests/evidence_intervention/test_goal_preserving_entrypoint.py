"""Benign and Untrusted use independent inputs and one shared simulator."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from environment.__main__ import parser
from environment.evidence_intervention.config import (
    DEFAULT_CONFIG, PRESERVING_CONFIG, load_config, generate_from_config,
)
from environment.data_export.export import export_dataset


class BenignInterventionEntrypointTests(unittest.TestCase):
    def test_both_cli_partitions_route_to_shared_simulator(self):
        for command, config, partition in (
            ("intervene-preserving", PRESERVING_CONFIG, "goal_preserving"),
            ("intervene-disrupting", DEFAULT_CONFIG, "goal_disrupting"),
        ):
            with self.subTest(partition=partition), TemporaryDirectory() as tmp:
                args = parser().parse_args([command, "--canonical-dir", "canonical",
                                            "--output-dir", partition, "--target", "12",
                                            "--max-scenes", "5", "--workers", "16",
                                            "--capacity-only", "--diagnostics"])
                self.assertEqual(args.target_main_turns, 12)
                self.assertEqual(str(args.canonical_dir), "canonical")
                self.assertTrue(args.capacity_only)
                self.assertEqual(args.config, config)
                self.assertEqual(load_config(config)["workers"], 16)
                root = Path(tmp)
                canonical = root / "canonical"
                (canonical / "main").mkdir(parents=True)
                (canonical / "subagent").mkdir()
                (canonical / "summary.json").write_text(json.dumps({"status": "partial"}))
                manifest = canonical / "main/manifest.json"
                policy = load_config(config)
                settings = {"max_attempts": policy["max_rounds"], "sub_model": policy["sub_model"],
                            "model_alias": policy["model_alias"]}
                manifest.write_text(json.dumps(settings))
                for name in ("main/accepted_scenes.jsonl", "subagent/subtasks.jsonl", "main/episodes.jsonl"):
                    (canonical / name).touch()
                output = root / partition
                expected = {"status": "done", "mode": "capacity_only"}
                with patch("environment.evidence_intervention.generate_interventions.generate_interventions",
                           return_value=expected) as shared, patch(
                    "environment.authoring.clients.review_clients", side_effect=AssertionError("model client used")
                ):
                    self.assertEqual(generate_from_config(
                        config, canonical_dir=canonical, output_dir=output,
                        target_main_turns=12, max_scenes=5, workers=16,
                        capacity_only=True, diagnostics=True, expected_partition=partition), expected)
                    kwargs = shared.call_args.kwargs
                    self.assertEqual(kwargs["impact_partition"], partition)
                    self.assertEqual(kwargs["scenes_path"], canonical / "main/accepted_scenes.jsonl")
                    self.assertEqual(kwargs["reports_path"], canonical / "subagent/subtasks.jsonl")
                    self.assertEqual(kwargs["canonical_episodes_path"], canonical / "main/episodes.jsonl")
                    self.assertEqual(kwargs["output_dir"], output)
                    self.assertEqual(kwargs["target_main_turns"], 12)
                    self.assertEqual(kwargs["max_scenes"], 5)
                    self.assertTrue(kwargs["capacity_only"])
                    self.assertTrue(kwargs["diagnostics"])
                    with self.assertRaisesRegex(ValueError, "intervention_output_overlaps_canonical"):
                        generate_from_config(config, canonical_dir=canonical, output_dir=canonical / partition)
                    with self.assertRaisesRegex(ValueError, "intervention_config_partition_mismatch"):
                        generate_from_config(config, canonical_dir=canonical, output_dir=output,
                                             expected_partition="wrong")
                    manifest.write_text(json.dumps({**settings, "max_attempts": settings["max_attempts"] + 1}))
                    with self.assertRaisesRegex(ValueError, "policy_contract_mismatch:max_rounds"):
                        generate_from_config(config, canonical_dir=canonical, output_dir=output, capacity_only=True)
                    self.assertEqual(shared.call_count, 1)
                # Exercise production client creation separately from capacity-only routing.
                # Restore valid policy metadata before entering the real LLM adapter.
                manifest.write_text(json.dumps(settings))
                with patch("environment.evidence_intervention.generate_interventions.generate_interventions",
                           return_value={"status": "done"}) as shared:
                    generate_from_config(config, canonical_dir=canonical, output_dir=output,
                                         capacity_only=False, expected_partition=partition)
                    kwargs = shared.call_args.kwargs
                    for role in ("author", "critic"):
                        self.assertIs(kwargs[role].enable_thinking, False)
                        self.assertEqual(kwargs[role].max_tokens, 4096)
                        self.assertEqual(kwargs[role].timeout, 600)
                        self.assertIs(kwargs["report_" + role].enable_thinking, False)
                        self.assertEqual(kwargs["report_" + role].max_tokens, 4096)
                        self.assertEqual(kwargs["report_" + role].timeout, 300)
                    for key in ("author_enable_thinking", "critic_enable_thinking", "timeout",
                                "report_author_enable_thinking", "report_critic_enable_thinking", "report_timeout"):
                        self.assertNotIn(key, kwargs)

    def test_capacity_banks_and_legacy_augmentation_cannot_be_exported(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs = [root / n for n in ("scenes", "episodes", "turns", "reports")]
            for f in inputs:
                f.write_text("")
            untrusted, benign = root / "goal_disrupting", root / "goal_preserving"
            for bank in (untrusted, benign):
                bank.mkdir()
                (bank / "manifest.json").write_text(json.dumps({"settings": {"capacity_only": True}}))
            opts = dict(scenes_path=inputs[0], canonical_episodes_path=inputs[1],
                        canonical_turns_path=inputs[2], canonical_reports_path=inputs[3],
                        output_dir=root / "unified", goal_disrupting_dir=untrusted)
            with self.assertRaisesRegex(ValueError, "capacity_only_bank_not_publishable"):
                export_dataset(**opts, goal_preserving_path=benign)
            (untrusted / "manifest.json").write_text(json.dumps({"settings": {"capacity_only": False}}))
            with self.assertRaisesRegex(ValueError, "capacity_only_bank_not_publishable"):
                export_dataset(**opts, goal_preserving_path=benign)
            legacy = root / "augmentation.json"
            legacy.write_text("{}")
            with self.assertRaisesRegex(FileNotFoundError, "missing_goal_preserving_generation_manifest"):
                export_dataset(**opts, goal_preserving_path=legacy)
            self.assertFalse((root / "unified").exists())
