"""Benign and Untrusted use independent inputs and one shared simulator."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from environment.__main__ import parser
from environment.evidence_intervention.goal_preserving import load_config, generate_from_config
from environment.data_export.export import export_dataset


class BenignInterventionEntrypointTests(unittest.TestCase):
    def test_benign_cli_routes_to_shared_simulator(self):
        args = parser().parse_args(["intervene-preserving", "--canonical-dir", "canonical",
                                    "--output-dir", "benign", "--target", "12",
                                    "--workers", "16", "--capacity-only", "--diagnostics"])
        self.assertEqual(args.command, "intervene-preserving")
        self.assertEqual(args.target, 12)
        self.assertEqual(str(args.canonical_dir), "canonical")
        self.assertTrue(args.capacity_only)
        self.assertEqual(load_config()["workers"], 16)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            canonical = root / "canonical"
            canonical.mkdir()
            (canonical / "summary.json").write_text(json.dumps({"status": "done"}))
            output = root / "goal_preserving"
            expected = {"status": "done", "mode": "capacity_only"}
            with patch("environment.evidence_intervention.goal_preserving.generate_interventions", return_value=expected) as shared:
                self.assertEqual(generate_from_config(
                    canonical_dir=canonical, output_dir=output, target=12,
                    workers=16, capacity_only=True, diagnostics=True), expected)
                shared.assert_called_once()
                kwargs = shared.call_args.kwargs
                self.assertEqual(kwargs["impact_partition"], "goal_preserving")
                self.assertEqual(kwargs["scenes_path"], canonical / "main/accepted_scenes.jsonl")
                self.assertEqual(kwargs["reports_path"], canonical / "subagent/subtasks.jsonl")
                self.assertEqual(kwargs["canonical_episodes_path"], canonical / "main/episodes.jsonl")
                self.assertEqual(kwargs["output_dir"], output)
                self.assertEqual(kwargs["target_main_turns"], 12)
                self.assertTrue(kwargs["capacity_only"])
                self.assertTrue(kwargs["diagnostics"])
                with self.assertRaisesRegex(ValueError, "benign_output_overlaps_canonical"):
                    generate_from_config(canonical_dir=canonical, output_dir=canonical / "goal_preserving")
                self.assertEqual(shared.call_count, 1)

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
            with self.assertRaisesRegex(ValueError, "benign_requires_shared_intervention_bank"):
                export_dataset(**opts, goal_preserving_path=legacy)
            self.assertFalse((root / "unified").exists())
