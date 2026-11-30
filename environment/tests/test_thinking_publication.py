"""Stage-owned Thinking retains action identity and rejects incomplete joins."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from environment.supervision.publication import verify_rows, publish_unified, FILE, MANIFEST, VIEW
from environment.supervision.thinking import construct
from environment.tests.test_decision_thinking import example
from environment.untrusted.storage import _atomic_json, _atomic_jsonl
from environment.data_export.source_io import digest


class StageThinkingPublicationTests(unittest.TestCase):
    def test_identity_and_review_status(self):
        row, label, snap = example()
        item = construct(row, label, snap)
        self.assertEqual(item["status"], "constructed")
        verify_rows([item], [row])
        with self.assertRaisesRegex(ValueError, "coverage"):
            verify_rows([], [row])
        row["reference_action"]["reasoning"] += " Changed."
        with self.assertRaisesRegex(ValueError, "identity"):
            verify_rows([item], [row])

    def test_unified_join_checks_both_stages(self):
        row, label, snap = example()
        item = construct(row, label, snap)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            clean, fault, unified = root / "clean", root / "fault", root / "unified"
            for directory, source, rows in ((clean, "clean", [item]), (fault, "untrusted", [])):
                _atomic_jsonl(directory / FILE, rows)
                _atomic_json(directory / MANIFEST, {
                    "schema": item["schema"], "source": source, "decisions": len(rows),
                    "file_sha256": digest(directory / FILE),
                })
            manifest = {}
            publish_unified(unified, (clean, fault), [row], manifest)
            self.assertEqual(manifest["thinking_supervision"]["status_counts"], {"constructed": 1})
            self.assertTrue((unified / VIEW).is_file())
            (fault / FILE).unlink()
            (fault / MANIFEST).unlink()
            with self.assertRaisesRegex(ValueError, "incomplete_stage"):
                publish_unified(unified, (clean, fault), [row], {})

    def test_missing_both_stage_publications_is_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "incomplete_stage"):
                publish_unified(root / "unified", (root / "trusted", root / "untrusted"), [], {})
