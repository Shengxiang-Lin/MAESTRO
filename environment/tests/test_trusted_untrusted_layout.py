"""Python package layout matches the supported four-stage workflow."""
from __future__ import annotations

from pathlib import Path
from unittest import TestCase

from environment.trusted.subagent.config import DEFAULT_CONFIG as SUBAGENT_CONFIG
from environment.trusted.main.config import DEFAULT_CONFIG as MAIN_CONFIG
from environment.untrusted.config import DEFAULT_CONFIG as UNTRUSTED_CONFIG


class TrustedPackageLayoutTests(TestCase):
    def test_current_packages_have_no_retired_compatibility_directories(self):
        root = Path(__file__).resolve().parents[1]
        for dirname in ("implement_subtask", "base_orchestration",
                        "untrusted_orchestration"):
            self.assertFalse((root / dirname).exists(), dirname)
        for dirname in ("trusted/subagent", "trusted/main", "untrusted"):
            self.assertTrue((root / dirname / "__init__.py").is_file(),
                            dirname)
        for path in (SUBAGENT_CONFIG, MAIN_CONFIG, UNTRUSTED_CONFIG):
            self.assertTrue(path.is_file(), path)
        self.assertEqual(MAIN_CONFIG.name, "main_orchestration.yaml")
        self.assertEqual(UNTRUSTED_CONFIG.name, "untrusted_orchestration.yaml")
