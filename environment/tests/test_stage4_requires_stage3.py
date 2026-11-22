"""Stage 4 must never synthesize the clean history when Stage 3 is absent."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import yaml

from environment.untrusted_orchestration.config import (
    DEFAULT_CONFIG, load_config,
)
from environment.untrusted_orchestration.generate_turns import generate_turns
from environment.untrusted_orchestration.trusted_prefix import (
    compile_trusted_prefixes,
)
from environment.base_orchestration.trajectory_builder import build_episode
from environment.tests.current_stage1 import current_scene
from environment.tests.test_current_stage_pipeline import accepted_reports


class Stage3MandatoryTests(unittest.TestCase):
    def test_yaml_omits_or_nulls_clean_reference(self):
        source = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
        with TemporaryDirectory() as temp:
            config = Path(temp) / "stage4.yaml"
            for invalid in ("omitted", "null"):
                data = dict(source)
                data["input"] = dict(source["input"])
                if invalid == "omitted":
                    data["input"].pop("clean_episodes")
                else:
                    data["input"]["clean_episodes"] = None
                config.write_text(yaml.safe_dump(data), encoding="utf-8")
                with self.assertRaisesRegex(
                    ValueError, "untrusted_path_must_be_nonempty",
                ):
                    load_config(config)

    def test_direct_runner_requires_stage3_episode_file(self):
        with TemporaryDirectory() as temp:
            base = Path(temp)
            scenes, reports = base / "scenes.jsonl", base / "reports.jsonl"
            scenes.write_text("", encoding="utf-8")
            reports.write_text("", encoding="utf-8")
            with self.assertRaises(TypeError):
                generate_turns(
                    scenes_path=scenes, reports_path=reports,
                    output_dir=base / "without-stage3",
                )
            with self.assertRaisesRegex(
                FileNotFoundError,
                "stage4_requires_stage1_stage2_and_stage3_inputs",
            ):
                generate_turns(
                    scenes_path=scenes, reports_path=reports,
                    clean_episodes_path=base / "not-generated.jsonl",
                    output_dir=base / "missing-stage3",
                )

    def test_recompiler_cannot_publish_template_when_stage3_missing(self):
        scene = current_scene(0, "medium")
        reports = accepted_reports(scene)
        with self.assertRaises(TypeError):
            compile_trusted_prefixes(
                [scene], reports, max_rounds=16,
                sub_model="qwen3-8b", model_alias="model_1",
            )
        clean, _, _, status = build_episode(
            scene, reports, max_attempts=16, sub_model="qwen3-8b",
            model_alias="model_1",
        )
        self.assertEqual(status["status"], "accepted")
        accepted, checks = compile_trusted_prefixes(
            [scene], reports, max_rounds=16,
            sub_model="qwen3-8b", model_alias="model_1",
            clean_episodes={},
        )
        self.assertFalse(accepted)
        self.assertEqual(checks[0]["cause"],
                         "stage4_external_clean_reference_missing")
        accepted, checks = compile_trusted_prefixes(
            [scene], reports, max_rounds=16,
            sub_model="qwen3-8b", model_alias="model_1",
            clean_episodes={scene["task_id"]: clean},
        )
        self.assertEqual(checks[0]["status"], "accepted")
        self.assertEqual(accepted[scene["task_id"]], clean)


if __name__ == "__main__":
    unittest.main()
