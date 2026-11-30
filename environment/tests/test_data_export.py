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
    PAIR_SCHEMA, LEGACY_VIEW_FILES, PAIR_VIEW, VIEW_FILES, annotate_and_pair, verify_paired_views,
)
from environment.data_export.splits import (
    load_splits, make_splits, verify_splits,
)


class RendererProvenanceTests(unittest.TestCase):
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
    def test_published_single_turn_is_not_claimed_to_be_globally_recovered(self):
        from environment.data_export.export import _case_for_branch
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
        case = _case_for_branch(scene, clean, entry, journal, published=True)
        self.assertTrue(case["recovery"]["decision_accepted"])
        self.assertEqual(case["clean_case_id"], "clean:scene-1")
        self.assertNotIn("clean", case)
        self.assertIsNone(case["recovery"]["globally_recovered"])
        self.assertEqual(case["untrusted"]["publication_status"],
                         "single_turn_accepted")
        # Publication eligibility is independent of global recovery.
        self.assertTrue(case["recovery"]["decision_accepted"])


# Same-round Stage-3/4 view and counterfactual alignment contracts.
def _fixtures():
    clean = {
        "case_id": "clean:scene-1", "scene_id": "scene-1",
        "kind": "clean", "clean_reference_id": "clean-ref-1",
    }
    faulty = {
        "case_id": "scene-1-fork-round-02-candidate-001",
        "scene_id": "scene-1", "kind": "fault_injected",
        "clean_reference_id": "clean-ref-1",
        "untrusted": {"fork_round": 2},
        "recovery": {"decision_accepted": True},
    }
    stage3 = {
        "decision_id": "trusted:scene-1-round-02",
        "scene_id": "scene-1", "case_id": "clean:scene-1",
        "source": "clean", "decision_round": 2,
        "prompt": [{"role": "user", "content": "clean input"}],
        "reference_action": {"action": "complete", "reasoning": "Done.",
                             "params": {"answer": "2025"}},
    }
    stage4 = {
        "decision_id": "untrusted:scene-1-fork-round-02-candidate-001:round:02",
        "scene_id": "scene-1", "case_id": faulty["case_id"],
        "source": "untrusted", "decision_round": 2,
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
        self.assertEqual(pair["trusted_decision_id"], rows[0]["decision_id"])
        self.assertEqual(pair["untrusted_decision_id"], rows[1]["decision_id"])
        self.assertEqual(pair["clean_reference_id"], "clean-ref-1")
        self.assertEqual(pair["decision_round"], 2)
        self.assertTrue(pair["prompt_changed"])
        self.assertTrue(pair["reference_action_changed"])
        self.assertIsNone(pair["preference_label"])
        self.assertEqual(rows[0]["stage"], "trusted")
        self.assertEqual(rows[1]["stage"], "untrusted")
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
        broken[1]["untrusted"]["fork_round"] = 4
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

    def test_verified_paired_views_and_manifest_hashes(self):
        cases, rows = _fixtures()
        pairs = annotate_and_pair(cases, rows)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            views = {
                LEGACY_VIEW_FILES[0]: [rows[0]],
                LEGACY_VIEW_FILES[1]: [rows[1]],
                LEGACY_VIEW_FILES[2]: pairs,
            }
            for filename, items in views.items():
                _write(root / filename, items)
            manifest = {
                "derived_file_sha256": {
                    filename: digest(root / filename) for filename in LEGACY_VIEW_FILES
                },
                "paired_decisions": 1,
            }
            verify_paired_views(
                root, cases, rows, manifest=manifest, verify_hashes=True,
            )
            modified = deepcopy(rows[1])
            modified["paired_clean_decision_id"] = "fake"
            _write(root / LEGACY_VIEW_FILES[1], [modified])
            with self.assertRaisesRegex(ValueError, "view_mismatch"):
                verify_paired_views(root, cases, rows, manifest=manifest)
            _write(root / LEGACY_VIEW_FILES[1], [rows[1]])
            manifest["derived_file_sha256"][LEGACY_VIEW_FILES[2]] = "bad-hash"
            with self.assertRaisesRegex(ValueError, "view_hash_changed"):
                verify_paired_views(
                    root, cases, rows, manifest=manifest, verify_hashes=True,
                )

    def test_compact_pair_view_and_legacy_partial_rejected(self):
        cases, rows = _fixtures()
        pairs = annotate_and_pair(cases, rows)
        with TemporaryDirectory() as folder:
            root = Path(folder)
            _write(root / PAIR_VIEW, pairs)
            manifest = {"derived_file_sha256": {PAIR_VIEW: digest(root / PAIR_VIEW)},
                        "paired_decisions": len(pairs)}
            self.assertEqual(VIEW_FILES, (PAIR_VIEW,))
            verify_paired_views(root, cases, rows, manifest=manifest, verify_hashes=True)
            _write(root / LEGACY_VIEW_FILES[0], [rows[0]])
            with self.assertRaisesRegex(ValueError, "incomplete_paired_views"):
                verify_paired_views(root, cases, rows, manifest=manifest)
            (root / LEGACY_VIEW_FILES[0]).unlink()
            _write(root / PAIR_VIEW, [])
            with self.assertRaisesRegex(ValueError, "view_mismatch"):
                verify_paired_views(root, cases, rows, manifest=manifest)

    def test_stage4_manifest_uses_published_stage3_scene_subset(self):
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
                         root / "question/questions/scenes.jsonl")
        self.assertEqual(kwargs["clean_episodes_path"],
                         root / "trusted/main/episodes.jsonl")
        self.assertEqual(kwargs["clean_turns_path"],
                         root / "trusted/main/main_turns.jsonl")
        self.assertEqual(kwargs["untrusted_dir"], root / "untrusted")
        self.assertEqual(kwargs["trusted_reports_path"], root / "trusted/subagent/subtasks.jsonl")
        self.assertEqual(kwargs["output_dir"], root / "unified")
        self.assertIs(kwargs["progress"], False)

    def test_explicit_export_requires_trusted_reports(self):
        with self.assertRaises(SystemExit):
            main(["--scenes", "scenes.jsonl", "--clean-episodes", "episodes.jsonl",
                  "--clean-turns", "turns.jsonl", "--untrusted-dir", "untrusted",
                  "--output-dir", "unified"])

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
        owner = {"case_id": "clean:s", "scene_id": "s", "kind": "clean",
                 "question": "Q", "clean_reference_id": "r",
                 "clean": {"task_id": "s", "question": "Q",
                           "clean_reference_id": "r", "trajectory": [{"attempt": 1}]}}
        fault = {"case_id": "f", "kind": "fault_injected", "scene_id": "s",
                 "question": "Q", "clean_reference_id": "r",
                 "clean_case_id": "clean:s", "untrusted": {"episode": {}}}
        cases = [owner, fault]
        validate_case_references(cases, layout=CASE_LAYOUT)
        index = index_clean_cases(cases)
        resolved = with_clean_episode(fault, index)
        self.assertIs(resolved["clean"], owner["clean"])
        self.assertNotIn("clean", fault)
        self.assertNotIn("clean_case_id", resolved)
        self.assertIs(resolve_clean_episode(resolved, index), owner["clean"])
        validate_case_references([owner, resolved])
        with self.assertRaisesRegex(ValueError, "missing_clean_link"):
            validate_case_references([owner, resolved], layout=CASE_LAYOUT)
        for key, value in (("scene_id", "other"), ("clean_case_id", "clean:other"),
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
