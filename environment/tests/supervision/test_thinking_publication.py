"""Stage-owned Thinking retains action identity and rejects incomplete joins."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from environment.supervision.publication import (
    verify_rows, publish_stage, publish_unified, verify_unified, FILE, MANIFEST, VIEW,
    CONSTRUCTOR_FILES, constructor_source_hashes,
)
from environment.supervision.thinking.constructor import construct
from environment.tests.supervision.test_decision_thinking import example
from environment.evidence_intervention.storage import _atomic_json, _atomic_jsonl
from environment.data_export.source_io import digest


class StageThinkingPublicationTests(unittest.TestCase):
    def test_constructor_manifest_records_every_split_source(self):
        from environment.supervision import publication

        expected = {
            "thinking/constructor.py", "thinking/context.py", "thinking/relations.py",
            "thinking/witnesses.py", "thinking/progress.py",
        }
        expected |= {'../evidence_semantics/support.py', '../evidence_semantics/alternatives.py',
                     '../evidence_semantics/support_trace.py', '../evidence_semantics/policy.py',
                     '../evidence_semantics/materialized_support.py', '../evidence_semantics/public_records.py',
                     '../evidence_semantics/goal_rows.py', '../evidence_semantics/claim_comparison.py',
                     '../evidence_semantics/report_surface.py',
                     '../evidence_intervention/inspection/public_goal.py'}
        self.assertEqual(set(CONSTRUCTOR_FILES), expected)
        hashes = constructor_source_hashes()
        self.assertEqual(hashes, {
            name: digest(Path(publication.__file__).parent / name) for name in expected
        })
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for retired in ("clean", "benign", "untrusted"):
                with self.assertRaisesRegex(ValueError, "thinking_unknown_source"):
                    publish_stage(root, [], [], [], [], source=retired, progress=False)
            result = publish_stage(root, [], [], [], [], source="canonical", progress=False)
            self.assertEqual(result["constructor_source_sha256"], hashes)
            self.assertEqual(result["constructor_sha256"], hashes["thinking/constructor.py"])
            self.assertEqual(json.loads((root / MANIFEST).read_text()), result)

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

    def test_unified_join_checks_all_three_sources(self):
        row, label, snap = example()
        item = construct(row, label, snap)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            clean, fault, benign, unified = (root / name for name in ("clean", "fault", "benign", "unified"))
            for directory, source, rows in ((clean, "canonical", [item]), (fault, "goal_disrupting", []),
                                            (benign, "goal_preserving", [])):
                _atomic_jsonl(directory / FILE, rows)
                _atomic_json(directory / MANIFEST, {
                    "schema": item["schema"], "source": source, "decisions": len(rows),
                    "file_sha256": digest(directory / FILE),
                    "constructor_sha256": constructor_source_hashes()["thinking/constructor.py"],
                    "constructor_source_sha256": constructor_source_hashes(),
                    "constructed": len(rows), "requires_review": 0,
                })
            manifest = {}
            with self.assertRaisesRegex(ValueError, "incomplete_stage"):
                publish_unified(unified, (clean, fault), [row], manifest)
            publish_unified(unified, (clean, fault, benign), [row], manifest)
            self.assertEqual(manifest["thinking_supervision"]["status_counts"], {"constructed": 1})
            self.assertTrue((unified / VIEW).is_file())
            self.assertEqual(manifest["thinking_supervision"]["constructor_source_sha256"],
                             constructor_source_hashes())
            verify_unified(unified, manifest, [row], require_constructor=True)
            # Audit recorded frozen provenance independently of current source.
            meta = manifest["thinking_supervision"]
            meta["constructor_source_sha256"] = {
                name: "a" * 64 for name in CONSTRUCTOR_FILES
            }
            verify_unified(unified, manifest, [row], require_constructor=True)
            current_hashes = meta["constructor_source_sha256"]
            # Obsolete flat paths must not be silently accepted.
            meta["constructor_source_sha256"] = dict(current_hashes)
            meta["constructor_source_sha256"]["thinking.py"] = (
                meta["constructor_source_sha256"].pop("thinking/constructor.py")
            )
            with self.assertRaisesRegex(ValueError, "constructor_source_manifest_invalid"):
                verify_unified(unified, manifest, [row], require_constructor=True)
            meta["constructor_source_sha256"] = current_hashes
            meta.pop("constructor_source_sha256")
            with self.assertRaisesRegex(ValueError, "constructor_source_manifest_invalid"):
                verify_unified(unified, manifest, [row], require_constructor=True)

            original = json.loads((fault / MANIFEST).read_text())
            for key, value, error in (
                ("constructor_source_sha256", {}, "constructor_source_manifest_invalid"),
                ("constructor_source_sha256",
                 {**constructor_source_hashes(), "thinking/context.py": "0" * 64},
                 "constructor_source_drift"),
                ("constructor_sha256", "0" * 64, "constructor_source_drift"),
                ("constructed", 1, "stage_status_count_mismatch"),
            ):
                with self.subTest(key=key):
                    _atomic_json(fault / MANIFEST, {**original, key: value})
                    with self.assertRaisesRegex(ValueError, error):
                        publish_unified(root / "rejected", (clean, fault, benign), [row], {})
                    self.assertFalse((root / "rejected" / VIEW).exists())
            (fault / FILE).unlink()
            (fault / MANIFEST).unlink()
            with self.assertRaisesRegex(ValueError, "incomplete_stage"):
                publish_unified(unified, (clean, fault, benign), [row], {})

    def test_missing_both_stage_publications_is_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "incomplete_stage"):
                publish_unified(root / "unified", (root / "canonical", root / "goal_disrupting"), [], {})
