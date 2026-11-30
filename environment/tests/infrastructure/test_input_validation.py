"""Missing inputs must identify the canonical stage and exact paths."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from environment.input_validation import require_input_files


class InputValidationTests(unittest.TestCase):
    def test_missing_inputs_report_all_roles_and_paths(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            reports = root / "subtasks.jsonl"
            reports.write_text("")
            with self.assertRaises(FileNotFoundError) as ctx:
                require_input_files("untrusted", trusted_scenes=root / "accepted_scenes.jsonl",
                                    trusted_reports=reports, trusted_episodes=root / "episodes.jsonl")
            msg = str(ctx.exception)
            self.assertIn("untrusted_missing_inputs", msg)
            self.assertIn("trusted_scenes=" + str(root / "accepted_scenes.jsonl"), msg)
            self.assertIn("trusted_episodes=" + str(root / "episodes.jsonl"), msg)
            self.assertNotIn("trusted_reports=", msg)
