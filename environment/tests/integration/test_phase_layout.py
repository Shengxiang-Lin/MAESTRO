"""Python package layout matches the supported three-stage workflow."""
from __future__ import annotations

from pathlib import Path
from unittest import TestCase

from environment.trajectory_synthesis.config import DEFAULT_CONFIG as TRUSTED_CONFIG
from environment.evidence_intervention.config import DEFAULT_CONFIG as UNTRUSTED_CONFIG


class TrustedPackageLayoutTests(TestCase):
    def test_current_packages_have_no_retired_compatibility_directories(self):
        root = Path(__file__).resolve().parents[2]
        for dirname in ("implement_subtask", "base_orchestration",
                        "untrusted_orchestration", "generate_question", "trusted", "benign", "untrusted"):
            self.assertFalse((root / dirname).exists(), dirname)
        for dirname in ("task_construction", "trajectory_synthesis/subagent", "trajectory_synthesis/main", "evidence_intervention"):
            self.assertTrue((root / dirname / "__init__.py").is_file(),
                            dirname)
        for path in (TRUSTED_CONFIG, UNTRUSTED_CONFIG):
            self.assertTrue(path.is_file(), path)
        self.assertEqual(TRUSTED_CONFIG.name, "trajectory_synthesis.yaml")
        self.assertEqual(UNTRUSTED_CONFIG.name, "goal_disrupting.yaml")
