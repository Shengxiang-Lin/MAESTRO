"""Canonical Stage 1-4 YAML and CLI expose no fixed operational flags."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import yaml

from environment.__main__ import parser
from environment.config import (
    load_config as load_stage1, args_from_config, DEFAULT_CONFIG as STAGE1,
)
from environment.implement_subtask.config import (
    load_config as load_stage2,
    load_reporting_config,
    DEFAULT_CONFIG as STAGE2,
)
from environment.base_orchestration.config import (
    load_config as load_stage3, DEFAULT_CONFIG as STAGE3,
)
from environment.untrusted_orchestration.config import (
    load_config as load_stage4, DEFAULT_CONFIG as STAGE4,
)


class FixedConfigurationSurfaceTests(unittest.TestCase):
    def test_four_yaml_files_have_no_version_or_fixed_operational_flags(self):
        forbidden = {
            "version", "overwrite", "no_progress", "verbose_progress",
            "strict_replay", "freeze_dispatch",
        }
        for path in (STAGE1, STAGE2, STAGE3, STAGE4):
            with self.subTest(stage=path.name):
                raw = yaml.safe_load(path.read_text(encoding="utf-8"))
                self.assertNotIn("version", raw)
                for section, values in raw.items():
                    self.assertTrue(forbidden.isdisjoint(values), section)
                with TemporaryDirectory() as temp:
                    bad = deepcopy(raw)
                    bad["version"] = 1
                    config = Path(temp) / "invalid.yaml"
                    config.write_text(yaml.safe_dump(bad), encoding="utf-8")
                    loader = {
                        STAGE1: load_stage1,
                        STAGE2: load_stage2,
                        STAGE3: load_stage3,
                        STAGE4: load_stage4,
                    }[path]
                    with self.assertRaises(ValueError):
                        loader(config)

    def test_stage_flags_are_code_owned_not_configurable(self):
        for path, loader, section, forbidden in (
            (STAGE1, load_stage1, "generation", "overwrite"),
            (STAGE1, load_stage1, "generation", "no_progress"),
            (STAGE2, load_stage2, "implementation", "strict_replay"),
            (STAGE2, load_stage2, "reporting", "overwrite"),
            (STAGE3, load_stage3, "generation", "freeze_dispatch"),
            (STAGE3, load_stage3, "generation", "verbose_progress"),
            (STAGE4, load_stage4, "generation", "no_progress"),
        ):
            with self.subTest(stage=path.name, key=forbidden):
                with TemporaryDirectory() as temp:
                    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
                    raw[section][forbidden] = False
                    config = Path(temp) / "invalid.yaml"
                    config.write_text(yaml.safe_dump(raw), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        loader(config)
                    if path == STAGE2 and section == "reporting":
                        with self.assertRaises(ValueError):
                            load_reporting_config(config)

    def test_argparse_rejects_removed_overrides_for_every_command(self):
        removed = {
            "generate-questions": ("--no-progress", "--verbose-progress"),
            "quality": ("--no-progress",),
            "naturalize-subtasks": ("--no-progress",),
            "generate-main-turns": ("--no-progress",),
            "generate-untrusted-turns": ("--no-progress", "--overwrite"),
        }
        cli = parser()
        for cmd, options in removed.items():
            for flag in options:
                with self.subTest(command=cmd, option=flag):
                    with self.assertRaises(SystemExit):
                        cli.parse_args((cmd, flag))

    def test_automatic_stage1_flags_are_safe_constants(self):
        args = args_from_config(load_stage1(STAGE1))
        self.assertIs(args.overwrite, False)
        self.assertIs(args.no_progress, False)
        self.assertIs(args.verbose_progress, False)


if __name__ == "__main__":
    unittest.main()
