"""Unsplit, trainer-agnostic base data validation contracts."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from environment.data_export.audit import audit_dataset, audit_output
from environment.data_export.source_io import digest


def example():
    scenes = ("a", "b", "c")
    cases = [{
        "case_id": "canonical:" + scene,
        "scene_id": scene,
        "source": "canonical",
    } for scene in scenes]
    cases.append({
        "case_id": "fault:a:1",
        "scene_id": "a",
        "source": "goal_disrupting",
        "fault": {"atoms": [{"kind": "wrong_retrieval"}]},
        "recovery": {"decision_accepted": True},
    })
    decisions = []
    for scene in scenes:
        decisions.append({
            "decision_id": "canonical:" + scene,
            "case_id": "canonical:" + scene,
            "scene_id": scene,
            "source": "canonical",
            "decision_round": 1,
            "generation_mode": "llm_reviewed",
            "question": "Question " + scene,
            "visible_state": {"subtask_history": "History " + scene},
            "prompt": [{"role": "user", "content": "Prompt " + scene}],
            "reference_action": {
                "action": "complete",
                "reasoning": "Verified",
                "params": {"answer": scene},
            },
        })
    decisions.append({
        **deepcopy(decisions[0]),
        "decision_id": "goal_disrupting:a:1",
        "case_id": "fault:a:1",
        "source": "goal_disrupting",
        "decision_round": 2,
        "prompt": [{"role": "user", "content": "Next-decision prompt a"}],
    })
    labels = [{
        "schema": "maestro.decision_teacher",
        "decision_id": row["decision_id"],
        "case_id": row["case_id"],
        "scene_id": row["scene_id"],
        "ground_truth": row["scene_id"],
        "reference_action": deepcopy(row["reference_action"]),
        "reward_state": None,
    } for row in decisions]
    return cases, decisions, labels


class BaseAuditTests(unittest.TestCase):
    def test_reference_action_shape_is_shared_by_builder_and_audit(self):
        from environment.supervision.action_contract import reference_action_issue
        from environment.supervision.decisions import _build_decisions
        from environment.data_export.audit import _validate_action

        valid = {"action": "complete", "reasoning": "Checked", "params": {"answer": "A"}}
        delegated = {"action": "delegate_task", "reasoning": "Check", "params": {"tasks": [{}]}}
        for action in (valid, delegated, {**valid, "params": {"answer": ""}}):
            self.assertIsNone(reference_action_issue(action))
            _validate_action(action, "row")
        cases = [
            (None, "action_fields", "invalid_reference_action"),
            ({**valid, "extra": 1}, "action_fields", "invalid_reference_action"),
            ({**valid, "action": "other"}, "action_type", "invalid_reference_action"),
            ({**valid, "reasoning": " "}, "reasoning", "invalid_reference_action"),
            ({**valid, "params": []}, "action_params", "invalid_reference_action"),
            ({**delegated, "params": {"tasks": []}}, "delegate_tasks", "invalid_reference_delegation"),
            ({**delegated, "params": {"tasks": "x"}}, "delegate_tasks", "invalid_reference_delegation"),
            ({**valid, "params": {"answer": 1}}, "complete_answer", "invalid_reference_completion"),
        ]
        for action, issue, builder_error in cases:
            with self.subTest(issue=issue, action=action):
                self.assertEqual(reference_action_issue(action), issue)
                with self.assertRaisesRegex(ValueError, "base_data_quality:" + issue + ":row"):
                    _validate_action(action, "row")
                turn = {"task_id": "s", "round": 1, "sample_id": "s-round-01",
                        "output": action}
                with self.assertRaisesRegex(ValueError, builder_error + ":canonical:s-round-01"):
                    _build_decisions([("canonical", [turn], {"max_attempts": 16})],
                                     {"s": {}}, set(), {})


    def test_unsplit_valid_case_and_teacher(self):
        report = audit_dataset(*example())
        self.assertEqual(report["case_count"], 4)
        self.assertEqual(report["decision_count"], 4)
        self.assertEqual(report["source_counts"]["goal_disrupting"], 1)
        self.assertEqual(report["fault_decisions_by_kind"]["wrong_retrieval"], 1)

    def test_duplicate_same_prompt_same_label_reports_only(self):
        args = example()
        args[1][-1]["prompt"] = deepcopy(args[1][0]["prompt"])
        report = audit_dataset(*args)
        self.assertEqual(report["exact_duplicate_decision_rows"], 1)
        self.assertEqual(report["conflicting_prompt_groups"], 0)

    def test_conflicting_label_reports_in_base(self):
        args = example()
        args[1][-1]["prompt"] = deepcopy(args[1][0]["prompt"])
        args[1][-1]["reference_action"]["params"]["answer"] = "different"
        args[2][-1]["reference_action"] = deepcopy(
            args[1][-1]["reference_action"]
        )
        report = audit_dataset(*args)
        self.assertEqual(report["conflicting_prompt_groups"], 1)
        self.assertEqual(report["action_contract_conflict_groups"], 1)
        self.assertEqual(report["reasoning_only_variant_groups"], 0)

    def test_reasoning_variants_are_not_action_contract_conflicts(self):
        cases, decisions, labels = example()
        decisions[-1]["prompt"] = deepcopy(decisions[0]["prompt"])
        for row in (decisions[0], decisions[-1]):
            row["reference_action"] = {
                "action": "delegate_task", "reasoning": "Recheck the count.",
                "params": {"tasks": [{"task_instruction": "Count the records.",
                                      "context": "Returned records.",
                                      "model": "model_1", "tools": ["ExecuteCodeAction"]}]},
            }
        decisions[-1]["reference_action"]["reasoning"] = "Verify the number of returned records."
        for row, label in zip(decisions, labels):
            label["reference_action"] = deepcopy(row["reference_action"])
        report = audit_dataset(cases, decisions, labels)
        self.assertEqual(report["conflicting_prompt_groups"], 1)
        self.assertEqual(report["reasoning_only_variant_groups"], 1)
        self.assertEqual(report["action_contract_conflict_groups"], 0)
        self.assertEqual(report["decision_count"], 4)
        self.assertTrue(report["conflict_examples"][0]["reasoning_only_difference"])
        decisions[-1]["reference_action"]["params"]["tasks"][0]["tools"] = []
        labels[-1]["reference_action"] = deepcopy(decisions[-1]["reference_action"])
        report = audit_dataset(cases, decisions, labels)
        self.assertEqual(report["action_contract_conflict_groups"], 1)
        self.assertEqual(report["reasoning_only_variant_groups"], 0)

    def test_split_field_is_forbidden_in_base(self):
        args = example()
        args[1][0]["split"] = "train"
        with self.assertRaisesRegex(ValueError, "method_specific_split"):
            audit_dataset(*args)

    def test_teacher_action_mismatch_rejected(self):
        args = example()
        args[2][-1]["reference_action"]["params"]["answer"] = "wrong"
        with self.assertRaisesRegex(ValueError, "teacher_decision_alignment"):
            audit_dataset(*args)

    def test_unaccepted_branch_cannot_provide_positive_decision(self):
        args = example()
        args[0][-1]["recovery"]["decision_accepted"] = False
        with self.assertRaisesRegex(ValueError, "not_published_positive"):
            audit_dataset(*args)

    def test_reward_coverage_is_recomputed_from_private_labels(self):
        from environment.data_export.audit import require_reward_coverage
        from environment.evidence_intervention.rewards.decision_reward_state import SCHEMA, completion_proof_digest
        from environment.evidence_semantics.policy import SEMANTICS_VERSION
        cases, decisions, labels = example()
        quality = audit_dataset(cases, decisions, labels)
        self.assertEqual(quality["reward_state_coverage"]["missing"], len(labels))
        with self.assertRaisesRegex(ValueError, "production_reward_coverage_mismatch"):
            require_reward_coverage(quality)
        for row, label in zip(decisions, labels):
            proof = {"derived_answer": row["reference_action"]["params"]["answer"]}
            label["reward_state"] = {
                "schema": SCHEMA, "private_only": True, "scorable": True,
                "decision_round": row["decision_round"], "can_complete": True,
                "expected_completion_answer": proof["derived_answer"], "goal_assessment": proof,
                "decision_context": {"schema": SEMANTICS_VERSION,
                                     "completion_sha256": completion_proof_digest(proof)},
            }
        quality = audit_dataset(cases, decisions, labels)
        require_reward_coverage(quality)
        self.assertEqual(quality["reward_state_coverage"]["valid_by_source"], quality["source_counts"])
        for mutation, category in (
            ({"decision_round": 99}, "invalid"),
            ({"private_only": False}, "invalid"),
            ({"decision_context": {}}, "invalid"),
            ({"eligible_task_count": 0}, "invalid"),
            ({"decision_semantics_version": SEMANTICS_VERSION}, "invalid"),
            ({"scorable": False}, "unscorable"),
        ):
            broken = deepcopy(labels)
            broken[0]["reward_state"].update(mutation)
            quality = audit_dataset(cases, decisions, broken)
            self.assertEqual(quality["reward_state_coverage"][category], 1)
            with self.assertRaisesRegex(ValueError, "production_reward_coverage_mismatch"):
                require_reward_coverage(quality)
        broken = deepcopy(labels)
        broken[0]["reward_state"].pop("decision_context")
        self.assertEqual(audit_dataset(cases, decisions, broken)["reward_state_coverage"]["invalid"], 1)

    def test_production_manifest_requires_all_three_nonempty_sources(self):
        from environment.data_export.audit import _require_production_manifest
        from environment.data_export.cases import CASE_LAYOUT
        from environment.data_export.pairing import PAIR_SCHEMA, PAIR_VIEW
        from environment.data_export.source_io import SOURCE_NAMES
        manifest = {
            "source_sha256": {name: "a" * 64 for name in SOURCE_NAMES},
            "final_journal_fingerprints": {partition: {"sha256": "b" * 64, "indexed": 2, "present": 1, "missing": 1}
                                           for partition in ("goal_preserving", "goal_disrupting")},
            "schema": "maestro.orchestration_dataset",
            "case_layout": CASE_LAYOUT, "pair_schema": PAIR_SCHEMA,
            "base_file_sha256": {"cases.jsonl": "fixture"},
            "derived_file_sha256": {PAIR_VIEW: "fixture"},
            **{name: {"schema": "fixture"} for name in (
                "private_context", "evidence_context", "decision_supervision", "thinking_supervision")},
            "decision_sources": {"canonical": 2, "goal_disrupting": 1, "goal_preserving": 1},
        }
        _require_production_manifest(manifest, {"cases.jsonl"})
        invalid_journals = deepcopy(manifest)
        invalid_journals["final_journal_fingerprints"]["goal_preserving"]["missing"] = 0
        with self.assertRaisesRegex(ValueError, "production_final_journal_fingerprint"):
            _require_production_manifest(invalid_journals, {"cases.jsonl"})
        missing = deepcopy(manifest)
        missing["source_sha256"].pop("goal_preserving_claim_snapshots")
        with self.assertRaisesRegex(ValueError, "production_source_fingerprint_set"):
            _require_production_manifest(missing, {"cases.jsonl"})
        with self.assertRaisesRegex(ValueError, "retired_sample_type_summary"):
            _require_production_manifest({**manifest, "sample_types": {}}, {"cases.jsonl"})
        for key in ("missing_decision_reward_states", "decision_reward_states_by_source"):
            with self.assertRaisesRegex(ValueError, "retired_reward_coverage_summary"):
                _require_production_manifest({**manifest, key: {}}, {"cases.jsonl"})
        for sources in ({"clean": 2, "intervention": 1, "benign": 1},
                        {"canonical": 2, "goal_disrupting": 1},
                        {"canonical": 2, "goal_disrupting": 1, "goal_preserving": 0}):
            with self.subTest(sources=sources), self.assertRaisesRegex(
                ValueError, "production_requires_three_nonempty_sources",
            ):
                _require_production_manifest({**manifest, "decision_sources": sources}, {"cases.jsonl"})

    def test_batch_input_fingerprints_cover_both_banks(self):
        from environment.data_export.source_io import batch_source_paths, source_hashes, verify_source_hashes
        with TemporaryDirectory() as tmp:
            paths = batch_source_paths(Path(tmp))
            for name, path in paths.items():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(name)
            expected = source_hashes(paths)
            self.assertEqual(len(expected), 18)
            verify_source_hashes(expected, paths)
            paths["goal_preserving_claim_snapshots"].write_text("modified")
            with self.assertRaisesRegex(ValueError, "unified_source_file_hash_mismatch"):
                verify_source_hashes(expected, paths)

    def test_final_journal_fingerprint_binds_slots_and_bytes(self):
        from environment.data_export.source_io import batch_source_paths, journal_fingerprints, verify_journal_fingerprints
        with TemporaryDirectory() as tmp:
            paths = batch_source_paths(Path(tmp))
            for partition in ("goal_preserving", "goal_disrupting"):
                index = paths[f"{partition}_round_index"]
                directory = index.parent / "journal"
                directory.mkdir(parents=True)
                index.write_text('{"round_sample_id": "a"}\n{"round_sample_id": "b"}\n')
                (directory / "000000.json").write_text('{"status": "accepted"}')
            expected = journal_fingerprints(paths)
            self.assertEqual(expected["goal_preserving"]["missing"], 1)
            verify_journal_fingerprints(expected, paths)
            directory = paths["goal_preserving_round_index"].parent / "journal"
            (directory / "000001.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "unified_final_journal_fingerprint_mismatch"):
                verify_journal_fingerprints(expected, paths)
            (directory / "000001.json").unlink()
            (directory / "000000.json").write_text("changed")
            with self.assertRaisesRegex(ValueError, "unified_final_journal_fingerprint_mismatch"):
                verify_journal_fingerprints(expected, paths)
            (directory / "000002.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "unindexed_final_journal"):
                journal_fingerprints(paths)

    def test_production_output_inventory(self):
        from environment.data_export.audit import production_files, verify_output_layout
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(len(production_files()), 13)
            for name in production_files():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            verify_output_layout(root, exact=True)
            (root / "audit.json").touch()
            verify_output_layout(root)
            with self.assertRaisesRegex(ValueError, "production_unexpected_files"):
                verify_output_layout(root, exact=True)
            (root / "private/obsolete.jsonl").touch()
            with self.assertRaisesRegex(ValueError, "production_unexpected_files"):
                verify_output_layout(root)
            (root / "private/obsolete.jsonl").unlink()
            (root / "views/thinking.jsonl").unlink()
            with self.assertRaisesRegex(ValueError, "production_missing_files"):
                verify_output_layout(root)

    def test_persisted_source_manifest_hash(self):
        cases, decisions, labels = example()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "private").mkdir()
            rows = {
                "cases.jsonl": cases,
                "decisions.jsonl": decisions,
                "private/decision_labels.jsonl": labels,
            }
            for name, content in rows.items():
                (root / name).write_text(
                    "".join(json.dumps(row) + "\n" for row in content),
                    encoding="utf-8",
                )
            hashes = {name: digest(root / name) for name in rows}
            (root / "manifest.json").write_text(json.dumps({
                "base_file_sha256": hashes,
            }), encoding="utf-8")
            self.assertEqual(
                audit_output(root, verify_manifest=True)["decision_count"], 4,
            )
            with self.assertRaisesRegex(ValueError, "production_requires_manifest_verification"):
                audit_output(root, require_production=True)
            with self.assertRaisesRegex(ValueError, "current_dataset_schema"):
                audit_output(root, verify_manifest=True, require_production=True)
            from environment.data_export.cases import CASE_LAYOUT
            from environment.data_export.pairing import PAIR_SCHEMA
            (root / "manifest.json").write_text(json.dumps({
                "schema": "maestro.orchestration_dataset",
                "case_layout": CASE_LAYOUT, "pair_schema": PAIR_SCHEMA,
                "base_file_sha256": hashes,
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing_manifest_section:derived_file_sha256"):
                audit_output(root, verify_manifest=True, require_production=True)
            (root / "decisions.jsonl").write_text(
                (root / "decisions.jsonl").read_text(encoding="utf-8") + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "checksum_changed"):
                audit_output(root, verify_manifest=True)


if __name__ == "__main__":
    unittest.main()
