"""Regression coverage for the shared private snapshot publication contract."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from environment.data_export.private_context import (
    CLAIM_FILE, CLAIM_SCHEMA, collect_private_context, publish_private_context,
    verify_private_context,
)
from environment.data_export.source_io import digest


class PrivateSnapshotContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / "raw_claims.jsonl"
        self.output = self.root / "unified"
        self.scenes = {"s": {"task_id": "s", "macro_graph": {}, "world": {}}}
        self.decisions = [
            {"case_id": "canonical:s", "scene_id": "s", "decision_round": 1},
            {"case_id": "canonical:s", "scene_id": "s", "decision_round": 2},
        ]
        self.claim = {
            "schema": CLAIM_SCHEMA, "private_only": True, "task_id": "s",
            "round_sample_id": "canonical:s", "main_can_act_from_round": 2,
            "claim_nodes": [{"observed_in_round": 1}],
        }

    def write_rows(self, path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows),
                        encoding="utf-8")

    def publish(self):
        self.write_rows(self.source, [self.claim])
        manifest = {}
        publish_private_context(self.output, scenes=self.scenes,
                                decisions=self.decisions, claim_path=self.source,
                                manifest=manifest)
        self.write_manifest(manifest)
        return manifest

    def write_manifest(self, manifest):
        (self.output / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    def verify(self):
        return verify_private_context(self.output, decisions=self.decisions)

    def rewrite_frozen(self, manifest, claims):
        path = self.output / CLAIM_FILE
        self.write_rows(path, claims)
        meta = manifest["private_context"]
        meta["file_sha256"][CLAIM_FILE] = digest(path)
        meta["present_claim_snapshots"] = len(claims)
        self.write_manifest(manifest)

    def test_raw_bank_filters_unused_but_frozen_bank_rejects_it(self):
        extra = dict(self.claim, round_sample_id="unused")
        self.write_rows(self.source, [self.claim, extra])
        _, claims, counts = collect_private_context(self.scenes, self.decisions, self.source)
        self.assertEqual(claims, [self.claim])
        self.assertEqual(counts["missing_claim_snapshots"], 0)
        manifest = self.publish()
        self.assertEqual(self.verify()["present_claim_snapshots"], 1)
        self.rewrite_frozen(manifest, [self.claim, extra])
        with self.assertRaisesRegex(ValueError, "identity_mismatch"):
            self.verify()

    def test_round_types_are_strict_even_with_updated_checksum(self):
        manifest = self.publish()
        for bad in (2.0, "2", True):
            with self.subTest(round=bad):
                invalid = dict(self.claim, main_can_act_from_round=bad)
                self.write_rows(self.source, [invalid])
                with self.assertRaisesRegex(ValueError, "invalid_claim_snapshot"):
                    collect_private_context(self.scenes, self.decisions, self.source)
                self.rewrite_frozen(manifest, [invalid])
                with self.assertRaisesRegex(ValueError, "identity_mismatch"):
                    self.verify()

    def test_shared_schema_and_privacy_check_rejects_invalid_snapshots(self):
        manifest = self.publish()
        for invalid in (dict(self.claim, schema="wrong"), dict(self.claim, private_only=False)):
            self.write_rows(self.source, [invalid])
            with self.assertRaisesRegex(ValueError, "invalid_claim_snapshot"):
                collect_private_context(self.scenes, self.decisions, self.source)
            self.rewrite_frozen(manifest, [invalid])
            with self.assertRaisesRegex(ValueError, "schema_mismatch"):
                self.verify()

    def test_duplicate_and_future_claims_remain_rejected(self):
        manifest = self.publish()
        future = deepcopy(self.claim)
        future["claim_nodes"][0]["observed_in_round"] = 2
        for rows, raw_error, frozen_error in (
            ([self.claim, self.claim], "duplicate_claim", "identity_mismatch"),
            ([future], "future_claim", "future_information"),
        ):
            with self.subTest(raw_error=raw_error):
                self.write_rows(self.source, rows)
                with self.assertRaisesRegex(ValueError, raw_error):
                    collect_private_context(self.scenes, self.decisions, self.source)
                self.rewrite_frozen(manifest, rows)
                with self.assertRaisesRegex(ValueError, frozen_error):
                    self.verify()

    def test_case_cannot_be_bound_to_two_scenes(self):
        self.publish()
        self.scenes["other"] = {"task_id": "other", "macro_graph": {}, "world": {}}
        self.decisions.append({"case_id": "canonical:s", "scene_id": "other",
                               "decision_round": 3})
        with self.assertRaisesRegex(ValueError, "case_scene_conflict"):
            collect_private_context(self.scenes, self.decisions, self.source)


if __name__ == "__main__":
    unittest.main()
