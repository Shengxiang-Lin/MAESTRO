"""Canonical paired data + immutable Scene split regression tests."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from environment.data_export.source_io import digest, verify_renderer_hash
from environment.data_export.export import (
    _accepted_scene_input_path, main,
)
from environment.data_export.pairing import (
    PAIR_SCHEMA, PAIR_VIEW, VIEW_FILES, annotate_and_pair, verify_paired_views,
)
from environment.data_export.splits import (
    load_splits, make_splits, verify_splits,
)


class PartitionIdentityTests(unittest.TestCase):
    def test_shared_identity_contract_preserves_distinct_training_joins(self):
        from environment.data_export import identity

        scene = "scene-A"
        raw = scene + "-fork-round-02-candidate-001"
        preserving = identity.unified_intervention_case_id("goal_preserving", raw)
        disrupting = identity.unified_intervention_case_id("goal_disrupting", raw)
        self.assertNotEqual(preserving, disrupting)
        self.assertEqual(identity.raw_intervention_case_id(preserving), raw)
        for case in (preserving, disrupting):
            self.assertTrue(identity.case_belongs_to_scene(case, scene))
            self.assertFalse(identity.case_belongs_to_scene(case, "scene-B"))
            key = identity.intervention_sample_id(case, 2)
            self.assertEqual(identity.split_training_sample_id(key), (case, 2))
        self.assertEqual(identity.split_training_sample_id(identity.canonical_decision_id(scene, 1)),
                         (identity.canonical_case_id(scene), 1))
        self.assertEqual(identity.canonical_case_id(scene), "canonical:scene-A")
        self.assertEqual(identity.canonical_decision_id(scene, 1), "canonical:scene-A-round-01")
        self.assertEqual(identity.intervention_decision_id("goal_preserving", raw, 2),
                         f"goal_preserving:{raw}:round:02")
        self.assertEqual(identity.intervention_decision_id("goal_disrupting", raw, 2),
                         f"goal_disrupting:{raw}:round:02")
        with self.assertRaises(ValueError):
            identity.split_training_sample_id("trusted:scene-A-round-01")
        self.assertFalse(identity.case_belongs_to_scene("clean:scene-A", scene))
        self.assertEqual(identity.pair_group_id(scene, 2), "scene-A:decision-round:02")
        with self.assertRaisesRegex(ValueError, "identity_partition"):
            identity.unified_intervention_case_id("benign", raw)
        with self.assertRaises(ValueError):
            identity.split_training_sample_id("unknown")

    def test_shared_reward_reader_preserves_bank_local_identity_and_rejects_duplicates(self):
        from environment.data_export.source_io import read_reward_snapshots
        from environment.data_export.identity import unified_intervention_case_id
        from environment.evidence_intervention.rewards.decision_reward_state import SCHEMA
        with TemporaryDirectory() as directory:
            root = Path(directory)
            raw = "question-fork-round-02-candidate-003"
            for source, answer in (("goal_preserving", "preserved"), ("goal_disrupting", "disrupted")):
                path = root / (source + ".jsonl")
                row = {"round_sample_id": raw, "decision_round": 2,
                       "state": {"schema": SCHEMA, "private_only": True,
                                 "decision_round": 2, "expected_completion_answer": answer}}
                line = json.dumps(row) + "\n"
                path.write_text(line, encoding="utf-8")
                self.assertEqual(read_reward_snapshots(path, partition=source),
                                 {(raw, 2): row["state"]})
                path.write_text(line + line, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "duplicate_" + source + "_reward_snapshot"):
                    read_reward_snapshots(path, partition=source)
                path.write_text(json.dumps({**row, "decision_round": True}) + "\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "invalid_" + source + "_reward_snapshot_identity"):
                    read_reward_snapshots(path, partition=source)
                for changes in ({"schema": "wrong"}, {"private_only": False},
                                {"decision_round": True}, {"decision_round": 3}):
                    invalid = {**row, "state": {**row["state"], **changes}}
                    path.write_text(json.dumps(invalid) + "\n", encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "reward_snapshot_contract"):
                        read_reward_snapshots(path, partition=source)
            self.assertNotEqual(unified_intervention_case_id("goal_preserving", raw),
                                unified_intervention_case_id("goal_disrupting", raw))

    def test_bank_local_slot_collision_does_not_change_stage_supervision(self):
        from environment.data_export.cases import qualify_preserving_export
        from environment.data_export.identity import unified_intervention_case_id
        raw = "question-fork-round-02-candidate-003"
        case = {"case_id": raw, "intervention": {"episode": {"round_sample_id": raw}}}
        decision = {"case_id": raw, "decision_id": "goal_preserving:" + raw + ":round:02",
                    "prompt": [{"role": "user", "content": "received evidence"}],
                    "reference_action": {"action": "complete"}}
        label = {"case_id": raw, "decision_id": decision["decision_id"],
                 "reward_state": {"decision_round": 2, "scorable": True}}
        claim = {"round_sample_id": raw, "main_can_act_from_round": 2}
        originals = deepcopy((case, decision, label, claim))
        cases, decisions, labels, claims = qualify_preserving_export(
            [case], [decision], [label], [claim])
        qualified = unified_intervention_case_id("goal_preserving", raw)
        self.assertNotEqual(qualified, unified_intervention_case_id("goal_disrupting", raw))
        self.assertEqual([cases[0]["case_id"], decisions[0]["case_id"],
                          labels[0]["case_id"], claims[0]["round_sample_id"]],
                         [qualified] * 4)
        self.assertEqual(decisions[0]["decision_id"], decision["decision_id"])
        self.assertEqual(decisions[0]["prompt"], decision["prompt"])
        self.assertEqual(decisions[0]["reference_action"], decision["reference_action"])
        self.assertEqual(labels[0]["reward_state"], label["reward_state"])
        self.assertEqual(cases[0]["intervention"], case["intervention"])
        self.assertEqual((case, decision, label, claim), originals)


class RendererProvenanceTests(unittest.TestCase):
    def test_generation_manifest_requires_current_contracts(self):
        from environment.data_export.source_io import settings_for, ROOT
        from environment.generation_manifest import source_fingerprints
        from environment.evidence_semantics.policy import CANONICAL_EPISODE_FORMAT, SEMANTICS_VERSION
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            scenes, turns = root / "scenes.jsonl", root / "turns.jsonl"
            scenes.write_text("[]", encoding="utf-8")
            renderer_hash = digest(ROOT / "environment/trajectory_synthesis/main/prompt_renderer.py")
            settings = {"max_attempts": 16, "sub_model": "qwen3-8b", "model_alias": "model_1"}
            manifest = root / "manifest.json"
            for phase, good, required in (
                ("canonical", {"episode_format": CANONICAL_EPISODE_FORMAT,
                             "evidence_semantics_version": SEMANTICS_VERSION,
                             "scenes_sha256": digest(scenes),
                             "source_code_sha256": {"environment/trajectory_synthesis/main/prompt_renderer.py": renderer_hash}, **settings},
                 ("episode_format", "evidence_semantics_version")),
                ("goal_disrupting", {"decision_semantics_version": SEMANTICS_VERSION,
                               "input_sha256": [digest(scenes)], "settings": {**settings, "impact_partition": "goal_disrupting"},
                               "source_code_sha256": {
                                   "environment/trajectory_synthesis/main/prompt_renderer.py": renderer_hash}},
                 ("decision_semantics_version",)),
                ("goal_preserving", {"decision_semantics_version": SEMANTICS_VERSION,
                               "input_sha256": [digest(scenes)], "settings": {**settings, "impact_partition": "goal_preserving"},
                               "source_code_sha256": {
                                   "environment/trajectory_synthesis/main/prompt_renderer.py": renderer_hash}},
                 ("decision_semantics_version",)),
            ):
                good["source_code_sha256"] = source_fingerprints("canonical" if phase == "canonical" else "intervention")
                manifest.write_text(json.dumps(good), encoding="utf-8")
                self.assertEqual(settings_for(turns, scenes, phase), settings)
                other_source = next(name for name in good["source_code_sha256"] if not name.endswith("prompt_renderer.py"))
                incomplete = {**good, "source_code_sha256": dict(good["source_code_sha256"])}
                incomplete["source_code_sha256"].pop(other_source)
                manifest.write_text(json.dumps(incomplete), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "generation_source_set_mismatch"):
                    settings_for(turns, scenes, phase)
                incomplete["source_code_sha256"][other_source] = "0" * 64
                manifest.write_text(json.dumps(incomplete), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "generation_source_drift"):
                    settings_for(turns, scenes, phase)
                manifest.write_text(json.dumps(good), encoding="utf-8")
                if phase == "canonical":
                    reports = root / "reports.jsonl"
                    reports.write_text("reports")
                    good["reports_sha256"] = digest(reports)
                    manifest.write_text(json.dumps(good), encoding="utf-8")
                    self.assertEqual(settings_for(turns, scenes, phase, reports_path=reports), settings)
                    reports.write_text("changed")
                    with self.assertRaisesRegex(ValueError, "canonical_report_manifest_hash_mismatch"):
                        settings_for(turns, scenes, phase, reports_path=reports)
                if phase != "canonical":
                    other = "goal_preserving" if phase == "goal_disrupting" else "goal_disrupting"
                    with self.assertRaisesRegex(ValueError, "generation_partition_mismatch"):
                        settings_for(turns, scenes, other)
                with self.assertRaisesRegex(ValueError, "unknown_generation_phase"):
                    settings_for(turns, scenes, "untrusted")
                retired = dict(good)
                retired.pop("source_code_sha256")
                if phase == "canonical":
                    retired["code_sha256"] = {"prompt_renderer.py": renderer_hash}
                else:
                    retired["source_code_sha256"] = {
                        "../trajectory_synthesis/main/prompt_renderer.py": renderer_hash,
                    }
                manifest.write_text(json.dumps(retired), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "renderer_hash_missing"):
                    settings_for(turns, scenes, phase)
                for field in required:
                    for value in (None, "retired"):
                        invalid = dict(good)
                        if value is None:
                            invalid.pop(field)
                        else:
                            invalid[field] = value
                        manifest.write_text(json.dumps(invalid), encoding="utf-8")
                        with self.assertRaisesRegex(ValueError, "generation_contract_mismatch"):
                            settings_for(turns, scenes, phase)

    def test_renderer_hash_is_required_and_exact(self):
        with TemporaryDirectory() as tmp:
            renderer = Path(tmp) / "renderer.py"
            renderer.write_text("current renderer")
            verify_renderer_hash(digest(renderer), renderer, "trusted")
            with self.assertRaisesRegex(ValueError, "renderer_hash_missing"):
                verify_renderer_hash(None, renderer, "trusted")
            with self.assertRaisesRegex(ValueError, "renderer_drift"):
                verify_renderer_hash("not-the-current-hash", renderer, "trusted")


class FrozenSplitTests(unittest.TestCase):
    def test_exact_scene_group_counts_and_fixed_assignment(self):
        scene_ids = ["scene-" + str(i) for i in range(10)]
        result = make_splits(scene_ids, seed=17)
        self.assertEqual(result["counts"], {
            "train": 8, "val": 1, "test": 1,
        })
        self.assertEqual(
            result, make_splits(list(reversed(scene_ids)), seed=17),
        )
        self.assertEqual(verify_splits(result, scene_ids),
                         result["scene_to_split"])
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "splits.json"
            file.write_text(json.dumps(result), encoding="utf-8")
            self.assertEqual(load_splits(file, scene_ids), result)
            with self.assertRaisesRegex(ValueError, "coverage"):
                load_splits(file, scene_ids[:-1])

    def test_no_independent_split_of_fault_candidates(self):
        scenes = ["scene-A", "scene-B", "scene-C", "scene-D"]
        assignments = make_splits(scenes)["scene_to_split"]
        all_cases = [
            (scene, variant) for scene in scenes
            for variant in ("clean", "wrong_entity", "computation")
        ]
        for scene in scenes:
            self.assertEqual(len({
                assignments[s] for s, variant in all_cases if s == scene
            }), 1)


class SingleTurnCaseSemanticsTests(unittest.TestCase):
    def test_collect_keeps_only_published_cases_and_checks_episode_identity(self):
        from environment.data_export.cases import collect_intervention_cases
        scene = {"task_id": "s", "question": "Q"}
        clean = {"clean_reference_id": "r"}
        episode = {"task_id": "s", "branch_round": 2, "clean_reference_id": "r", "outcome": "private"}
        journal = {"task_id": "s", "round_sample_id": "accepted", "status": "single_turn_accepted",
                   "episode": episode, "private_audit": {"parallel_batches_verified": True}}
        public = {k: v for k, v in episode.items() if k != "outcome"}
        public["round_sample_id"] = "accepted"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "journal").mkdir()
            entries = [{"round_sample_id": sid, "main_decision_round": 2, "question_id": "s"}
                       for sid in ("accepted", "diagnostic")]
            (root / "round_index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in entries))
            (root / "episodes.jsonl").write_text(json.dumps(public) + "\n")
            (root / "journal/000000.json").write_text(json.dumps(journal))
            (root / "journal/000001.json").write_text(json.dumps({**journal, "round_sample_id": "diagnostic",
                                                                "status": "rejected"}))
            for source in ("goal_preserving", "goal_disrupting"):
                cases, counts = collect_intervention_cases(root, {"s": scene}, {"s": clean}, source=source)
                self.assertEqual([c["case_id"] for c in cases], ["accepted"])
                self.assertEqual(cases[0]["source"], source)
                self.assertEqual(counts, {"accepted": 1, "diagnostic": 1})
            (root / "episodes.jsonl").write_text(json.dumps({**public, "branch_round": 3}) + "\n")
            with self.assertRaisesRegex(ValueError, "published_episode_journal_drift"):
                collect_intervention_cases(root, {"s": scene}, {"s": clean}, source="goal_disrupting")

    def test_published_single_turn_is_not_claimed_to_be_globally_recovered(self):
        from environment.data_export.cases import intervention_case
        scene = {"task_id": "scene-1", "question": "Check the evidence"}
        clean = {"clean_reference_id": "clean-1"}
        sample_id = "scene-1-fork-round-02-candidate-001"
        entry = {"round_sample_id": sample_id, "main_decision_round": 2}
        journal = {
            "task_id": "scene-1",
            "round_sample_id": sample_id,
            "status": "single_turn_accepted",
            "episode": {
                "task_id": "scene-1", "branch_round": 2,
                "clean_reference_id": "clean-1",
                "format": "maestro_untrusted_single_turn.v1",
            },
            "private_audit": {"parallel_batches_verified": True},
        }
        case = intervention_case(scene, clean, entry, journal, published=True, source="goal_disrupting")
        self.assertTrue(case["recovery"]["decision_accepted"])
        self.assertEqual(case["clean_case_id"], "canonical:scene-1")
        self.assertNotIn("clean", case)
        self.assertNotIn("globally_recovered", case["recovery"])
        self.assertNotIn("publication_status", case["intervention"])
        self.assertEqual(case["source"], "goal_disrupting")
        self.assertEqual(case["recovery"]["publication_status"],
                         "single_turn_accepted")
        preserving = intervention_case(scene, clean, entry, journal, published=True,
                                       source="goal_preserving")
        self.assertEqual(preserving, {**case, "source": "goal_preserving"})
        self.assertNotIn("benign", preserving)
        with self.assertRaisesRegex(ValueError, "invalid_intervention_source"):
            intervention_case(scene, clean, entry, journal, published=True, source="canonical")


# Same-round Stage-3/4 view and counterfactual alignment contracts.
def _fixtures():
    clean = {
        "case_id": "canonical:scene-1", "scene_id": "scene-1",
        "source": "canonical", "clean_reference_id": "clean-ref-1",
    }
    faulty = {
        "case_id": "scene-1-fork-round-02-candidate-001",
        "scene_id": "scene-1", "source": "goal_disrupting",
        "clean_reference_id": "clean-ref-1",
        "intervention": {"decision_round": 2},
        "recovery": {"decision_accepted": True},
    }
    stage3 = {
        "decision_id": "canonical:scene-1-round-02",
        "scene_id": "scene-1", "case_id": "canonical:scene-1",
        "source": "canonical", "decision_round": 2,
        "prompt": [{"role": "user", "content": "clean input"}],
        "reference_action": {"action": "complete", "reasoning": "Done.",
                             "params": {"answer": "2025"}},
    }
    stage4 = {
        "decision_id": "goal_disrupting:scene-1-fork-round-02-candidate-001:round:02",
        "scene_id": "scene-1", "case_id": faulty["case_id"],
        "source": "goal_disrupting", "decision_round": 2,
        "prompt": [{"role": "user", "content": "faulty input"}],
        "reference_action": {"action": "delegate_task", "reasoning": "Verify.",
                             "params": {"tasks": [{"task_instruction": "Verify."}]}},
    }
    return [clean, faulty], [stage3, stage4]


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )


class PairingTests(unittest.TestCase):
    def test_explicit_trust_tag_and_same_scene_round_alignment(self):
        cases, rows = _fixtures()
        before_prompt = deepcopy(rows[1]["prompt"])
        before_action = deepcopy(rows[1]["reference_action"])
        pairs = annotate_and_pair(cases, rows)
        self.assertEqual(len(pairs), 1)
        pair = pairs[0]
        self.assertEqual(pair["schema"], PAIR_SCHEMA)
        self.assertEqual(pair["canonical_decision_id"], rows[0]["decision_id"])
        self.assertEqual(pair["intervention_decision_id"], rows[1]["decision_id"])
        self.assertEqual(pair["clean_reference_id"], "clean-ref-1")
        self.assertEqual(pair["decision_round"], 2)
        self.assertTrue(pair["prompt_changed"])
        self.assertTrue(pair["reference_action_changed"])
        self.assertIsNone(pair["preference_label"])
        for row in rows:
            self.assertNotIn("stage", row)
            self.assertNotIn("sample_type", row)
        self.assertEqual(rows[0]["trust_label"], "trusted")
        self.assertEqual(rows[1]["trust_label"], "untrusted")
        self.assertEqual(rows[1]["paired_clean_decision_id"],
                         rows[0]["decision_id"])
        self.assertEqual(rows[1]["paired_clean_case_id"], cases[0]["case_id"])
        self.assertEqual(rows[0]["pair_group_id"], rows[1]["pair_group_id"])
        self.assertEqual(rows[1]["prompt"], before_prompt)
        self.assertEqual(rows[1]["reference_action"], before_action)
        # Idempotent: validate previously attached fields on re-export.
        self.assertEqual(annotate_and_pair(cases, rows), pairs)

    def test_retired_metadata_is_rejected_instead_of_silently_reused(self):
        cases, rows = _fixtures()
        for field in ("stage", "sample_type"):
            invalid = deepcopy(rows)
            invalid[0][field] = "canonical"
            with self.assertRaisesRegex(ValueError, "retired_decision_metadata"):
                annotate_and_pair(cases, invalid)

    def test_reject_missing_wrong_round_and_bad_reference(self):
        cases, rows = _fixtures()
        with self.assertRaisesRegex(ValueError, "missing_same_round_clean_decision"):
            annotate_and_pair(cases, [rows[1]])
        broken = deepcopy(rows)
        broken[1]["decision_round"] = 3
        # A prior call annotated this row; clear the old group label to
        # isolate the missing same-round pairing validation.
        broken[1].pop("pair_group_id", None)
        with self.assertRaisesRegex(ValueError, "missing_same_round_clean_decision"):
            annotate_and_pair(cases, broken)
        broken = deepcopy(cases)
        broken[1]["clean_reference_id"] = "other-ref"
        with self.assertRaisesRegex(ValueError, "clean_reference_mismatch"):
            annotate_and_pair(broken, deepcopy(rows))
        broken = deepcopy(cases)
        broken[1]["intervention"]["decision_round"] = 4
        with self.assertRaisesRegex(ValueError, "fork_decision_round_mismatch"):
            annotate_and_pair(broken, deepcopy(rows))
        broken = deepcopy(cases)
        broken[1]["scene_id"] = "scene-2"
        with self.assertRaisesRegex(ValueError, "cross_scene_pair"):
            annotate_and_pair(broken, deepcopy(rows))
        broken = deepcopy(cases)
        broken[1]["recovery"]["decision_accepted"] = False
        with self.assertRaisesRegex(ValueError, "nonpublished_fault_decision"):
            annotate_and_pair(broken, deepcopy(rows))

    def test_verified_pair_view_rejects_tampering_and_obsolete_manifest(self):
        cases, rows = _fixtures()
        pairs = annotate_and_pair(cases, rows)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            _write(root / PAIR_VIEW, pairs)
            manifest = {"derived_file_sha256": {PAIR_VIEW: digest(root / PAIR_VIEW)},
                        "paired_decisions": len(pairs)}
            self.assertEqual(VIEW_FILES, (PAIR_VIEW,))
            verify_paired_views(root, cases, rows, manifest=manifest, verify_hashes=True)
            manifest["derived_file_sha256"]["views/trusted_decisions.jsonl"] = "obsolete"
            with self.assertRaisesRegex(ValueError, "manifest_view_file_set"):
                verify_paired_views(root, cases, rows, manifest=manifest)
            del manifest["derived_file_sha256"]["views/trusted_decisions.jsonl"]
            _write(root / PAIR_VIEW, [])
            with self.assertRaisesRegex(ValueError, "view_mismatch"):
                verify_paired_views(root, cases, rows, manifest=manifest)
            with self.assertRaisesRegex(ValueError, "view_hash_changed"):
                verify_paired_views(root, cases, rows, manifest=manifest, verify_hashes=True)

    def test_untrusted_manifest_uses_published_trusted_scene_subset(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            full = root / "stage1" / "questions" / "scenes.jsonl"
            turns = root / "stage3" / "main_turns.jsonl"
            accepted = turns.parent / "accepted_scenes.jsonl"
            scene1 = {"task_id": "scene-1", "question": "One"}
            scene2 = {"task_id": "scene-2", "question": "Two"}
            scenes = {"scene-1": scene1, "scene-2": scene2}
            clean = {"scene-1": {"task_id": "scene-1"}}
            _write(full, [scene1, scene2])
            _write(accepted, [scene1])
            self.assertEqual(
                _accepted_scene_input_path(turns, scenes, clean),
                accepted,
            )
            _write(accepted, [scene2])
            with self.assertRaisesRegex(
                ValueError, "trusted_accepted_scenes_differ_from_clean_bank",
            ):
                _accepted_scene_input_path(turns, scenes, clean)
            accepted.unlink()
            with self.assertRaisesRegex(FileNotFoundError, "trusted_accepted_scenes_missing"):
                _accepted_scene_input_path(turns, scenes, clean)


class BatchCLIContractTests(unittest.TestCase):
    def test_batch_directory_resolves_all_inputs_without_manual_paths(self):
        with patch(
            "environment.data_export.export.export_dataset",
            return_value={"paired_decisions": 2},
        ) as exported:
            self.assertEqual(main([
                "--batch-dir", "environment/data/batches/final_500_2000",
                "--no-progress",
            ]), 0)
        root = Path("environment/data/batches/final_500_2000")
        kwargs = exported.call_args.kwargs
        self.assertEqual(kwargs["scenes_path"],
                         root / "tasks/questions/scenes.jsonl")
        self.assertEqual(kwargs["canonical_episodes_path"],
                         root / "canonical/main/episodes.jsonl")
        self.assertEqual(kwargs["canonical_turns_path"],
                         root / "canonical/main/main_turns.jsonl")
        self.assertEqual(kwargs["goal_disrupting_dir"], root / "goal_disrupting")
        self.assertEqual(kwargs["goal_preserving_path"], root / "goal_preserving")
        self.assertEqual(kwargs["canonical_reports_path"], root / "canonical/subagent/subtasks.jsonl")
        self.assertEqual(kwargs["output_dir"], root / "unified")
        self.assertIs(kwargs["progress"], False)

    def test_explicit_export_requires_trusted_reports(self):
        with self.assertRaises(SystemExit):
            main(["--scenes", "scenes.jsonl", "--canonical-episodes", "episodes.jsonl",
                  "--canonical-turns", "turns.jsonl", "--goal-disrupting-dir", "untrusted",
                  "--output-dir", "unified"])

    def test_explicit_export_requires_both_intervention_banks(self):
        with self.assertRaises(SystemExit):
            main(["--scenes", "scenes.jsonl", "--canonical-episodes", "episodes.jsonl",
                  "--canonical-turns", "turns.jsonl", "--goal-disrupting-dir", "disrupting",
                  "--canonical-reports", "reports.jsonl", "--output-dir", "unified"])

    def test_batch_directory_rejects_ambiguous_input_override(self):
        with self.assertRaises(SystemExit):
            main([
                "--batch-dir", "batch", "--scenes", "other.jsonl",
            ])


class CompactCaseReferenceTests(unittest.TestCase):
    def test_resolve_link_without_copy_and_reject_mismatch(self):
        from environment.data_export.cases import (
            CASE_LAYOUT, index_clean_cases, resolve_clean_episode,
            validate_case_references, with_clean_episode,
        )
        owner = {"case_id": "canonical:s", "scene_id": "s", "source": "canonical",
                 "question": "Q", "clean_reference_id": "r",
                 "clean": {"task_id": "s", "question": "Q",
                           "clean_reference_id": "r", "trajectory": [{"attempt": 1}]}}
        fault = {"case_id": "f", "source": "goal_disrupting", "scene_id": "s",
                 "question": "Q", "clean_reference_id": "r",
                 "clean_case_id": "canonical:s", "intervention": {"episode": {}}}
        cases = [owner, fault]
        validate_case_references(cases, layout=CASE_LAYOUT)
        for retired in ({"kind": "fault_injected"}, {"benign": {}}, {"untrusted": {}},
                        {"recovery": {"globally_recovered": None}},
                        {"intervention": {"fork_round": 2}},
                        {"intervention": {"publication_status": "accepted"}}):
            with self.assertRaisesRegex(ValueError, "invalid_source_contract"):
                validate_case_references([owner, {**fault, **retired}], layout=CASE_LAYOUT)
        index = index_clean_cases(cases)
        resolved = with_clean_episode(fault, index)
        self.assertIs(resolved["clean"], owner["clean"])
        self.assertNotIn("clean", fault)
        self.assertNotIn("clean_case_id", resolved)
        with self.assertRaisesRegex(ValueError, "missing_clean_link"):
            resolve_clean_episode(resolved, index)
        with self.assertRaisesRegex(ValueError, "missing_clean_link"):
            validate_case_references([owner, resolved], layout=CASE_LAYOUT)
        for key, value in (("scene_id", "other"), ("clean_case_id", "canonical:other"),
                           ("clean_reference_id", "wrong"), ("question", "wrong")):
            broken = {**fault, key: value}
            with self.assertRaisesRegex(ValueError, "case_reference:"):
                validate_case_references([owner, broken], layout=CASE_LAYOUT)
        with self.assertRaisesRegex(ValueError, "missing_clean_case"):
            validate_case_references([fault], layout=CASE_LAYOUT)
        with self.assertRaisesRegex(ValueError, "invalid_clean_link"):
            validate_case_references([owner, {**fault, "clean": owner["clean"]}],
                                     layout=CASE_LAYOUT)

if __name__ == "__main__":
    unittest.main()
