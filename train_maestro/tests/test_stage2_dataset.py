"""CPU contracts for canonical Environment -> MAESTRO GRPO conversion."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from environment.data_export.splits import make_splits
from train_maestro.data.prepare_grpo import convert, prepare, sample_id


def decision(scene: str, rnd: int, *, source: str = "untrusted",
             mode: str = "llm_reviewed") -> dict:
    case = f"{scene}-fork-round-02" if source == "untrusted" else f"clean:{scene}"
    did = (f"untrusted:{case}:round:{rnd:02d}" if source == "untrusted"
           else f"trusted:{scene}-round-{rnd:02d}")
    return {
        "decision_id": did, "case_id": case, "scene_id": scene,
        "source": source, "decision_round": rnd, "generation_mode": mode,
        "question": f"Question about {scene}",
        "prompt": [{"role": "user", "content": f"Visible {source} {scene} round {rnd}"}],
        "visible_state": {"subtask_history": "Visible Sub-Agent report"},
        "reference_action": {
            "action": "delegate_task", "reasoning": "Find evidence",
            "params": {"tasks": [{
                "task_instruction": "Verify the source",
                "model": "model_1", "tools": ["GoogleSearchAction"],
            }]},
        },
    }


def teacher(row: dict, *, scorable: bool = True) -> dict:
    state = None
    if row["source"] == "untrusted":
        state = {
            "schema": "maestro.decision_reward_state.v1",
            "scorable": scorable, "decision_round": row["decision_round"],
        }
    return {
        "decision_id": row["decision_id"],
        "scene_id": row["scene_id"],
        "case_id": row["case_id"],
        "ground_truth": "SECRET_GOLD",
        "reference_action": row["reference_action"],
        "reward_state": state,
    }


class Stage2CanonicalConversionTests(unittest.TestCase):
    def setUp(self):
        self.clean = decision("scene_A", 1, source="clean")
        self.fault = decision("scene_A", 2)
        self.fallback = decision("scene_B", 3, mode="contract_frozen")
        self.other = decision("scene_C", 2)
        self.decisions = [self.clean, self.fault, self.fallback, self.other]
        self.teachers = {row["decision_id"]: teacher(row) for row in self.decisions}
        self.splits = {"scene_A": "train", "scene_B": "val", "scene_C": "test"}

    def test_global_preserves_prompt_and_reward_state_join(self):
        rows, private, quality = convert(
            self.decisions, self.teachers, self.splits, reward_mode="global",
        )
        self.assertEqual(quality["selected_counts"], {
            "train": 1, "val": 0, "test": 1,
        })
        self.assertEqual(quality["excluded"]["clean_stage1_only"], 1)
        self.assertEqual(quality["excluded"]["non_reviewed:contract_frozen"], 1)
        row = rows["train"][0]
        self.assertEqual(row["prompt"], self.fault["prompt"])
        self.assertEqual(row["extra_info"]["sample_id"],
                         "scene_A-fork-round-02-decision-round-02")
        self.assertEqual(row["extra_info"]["decision_id"], self.fault["decision_id"])
        self.assertEqual(private[0]["round_sample_id"], self.fault["case_id"])
        self.assertEqual(private[0]["state"],
                         self.teachers[self.fault["decision_id"]]["reward_state"])
        self.assertNotIn("SECRET_GOLD", str(row["prompt"]))
        self.assertNotIn("reward_state", str(row["prompt"]))

    def test_clean_decisions_excluded_from_every_split_even_with_reward_state(self):
        decisions = list(self.decisions)
        for scene in ("scene_B", "scene_C"):
            decisions.append(decision(scene, 1, source="clean"))
        teachers = {row["decision_id"]: teacher(row) for row in decisions}
        for row in decisions:
            if row["source"] == "clean":
                teachers[row["decision_id"]]["reward_state"] = {
                    "schema": "maestro.decision_reward_state.v1",
                    "scorable": True, "decision_round": 1,
                }
        rows, private, quality = convert(
            decisions, teachers, self.splits, include_fallback=True,
        )
        self.assertEqual(quality["selected_by_source"], {"untrusted": 3})
        self.assertEqual(quality["excluded"]["clean_stage1_only"], 3)
        self.assertEqual(quality["selected_counts"], {"train": 1, "val": 1, "test": 1})
        self.assertEqual(len(private), 3)
        self.assertTrue(all(row["data_source"] == "maestro_untrusted"
                            for subset in rows.values() for row in subset))
        self.assertTrue(all(not entry["round_sample_id"].startswith("clean:")
                            for entry in private))

    def test_legacy_reward_modes_are_retired(self):
        for mode in ("da", "hybrid", "deterministic", "judge_only"):
            with self.assertRaises(ValueError):
                convert(self.decisions, self.teachers, self.splits, reward_mode=mode)

    def test_include_fallback_is_explicit(self):
        rows, _, _ = convert(
            self.decisions, self.teachers, self.splits,
            reward_mode="global", include_fallback=True,
        )
        self.assertEqual(len(rows["val"]), 1)

    def test_missing_and_unscorable_state_not_silently_trained(self):
        teachers = {key: dict(value) for key, value in self.teachers.items()}
        teachers[self.fault["decision_id"]]["reward_state"] = None
        teachers[self.other["decision_id"]]["reward_state"] = {
            **teachers[self.other["decision_id"]]["reward_state"],
            "scorable": False,
        }
        with self.assertRaisesRegex(ValueError, "No reward-compatible"):
            convert(self.decisions, teachers, self.splits, reward_mode="global")

    def test_shared_pool_filters_only_grpo_eligible_pairs(self):
        from train_maestro.data.shared import align_rewards
        pairs = {s: [] for s in ("train", "val", "test")}
        for i, d in enumerate((self.fault, self.fallback, self.other)):
            pairs[self.splits[d["scene_id"]]].append({
                "pair_id": f"p{i}", "scene_id": d["scene_id"],
                "decision_round": d["decision_round"],
                "sides": {"untrusted": {"decision_id": d["decision_id"], "prompt": d["prompt"]}}})
        extra = decision("scene_A", 4)
        rows, states, meta, report = align_rewards(
            pairs, self.decisions + [extra], self.teachers, self.splits)
        self.assertEqual(report["cer_pairs"], dict.fromkeys(pairs, 1))
        self.assertEqual(report["grpo_samples"], {"train":1,"val":0,"test":1})
        self.assertEqual(report["cer_only_pairs"], {"train":0,"val":1,"test":0})
        self.assertEqual(report["canonical_untrusted_outside_cer"], 1)
        self.assertEqual(len(states), 2)
        self.assertTrue(all("prompt" not in m for m in meta))
        pairs["train"][0]["sides"]["untrusted"]["prompt"] = [{"role":"user","content":"wrong"}]
        with self.assertRaisesRegex(ValueError,"decision mismatch"):
            align_rewards(pairs, self.decisions, self.teachers, self.splits)

    def test_frozen_scene_splits_are_stable(self):
        one = make_splits(["scene_A", "scene_B", "scene_C", "scene_D"], seed=17)
        two = make_splits(["scene_D", "scene_C", "scene_B", "scene_A"], seed=17)
        self.assertEqual(one, two)
        self.assertEqual(set(one["scene_to_split"].values()), {"train", "val", "test"})

    def test_cross_split_identical_prompt_fails(self):
        dup = decision("scene_C", 3)
        dup["prompt"] = self.fault["prompt"]
        teachers = {**self.teachers, dup["decision_id"]: teacher(dup)}
        with self.assertRaisesRegex(ValueError, "Cross-split"):
            convert([self.fault, dup], teachers, self.splits)

    def test_invalid_canonical_id_does_not_join_private_reward(self):
        broken = dict(self.fault, decision_id="untrusted:wrong-case:round:02")
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            sample_id(broken)


class Stage2CanonicalPreparationTests(unittest.TestCase):
    def test_dry_run_verifies_canonical_conversion_without_parquet(self):
        scenes = ["scene_A", "scene_B", "scene_C", "scene_D"]
        rows = [decision(scene, 2) for scene in scenes]
        labels = {row["decision_id"]: teacher(row) for row in rows}
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "unified"
            source.mkdir()
            (source / "manifest.json").write_text(
                '{"schema":"maestro.orchestration_dataset"}', encoding="utf-8",
            )
            output = Path(tmp) / "prepared"
            with patch(
                "train_maestro.data.prepare_grpo.load_unified",
                return_value=(
                    rows, labels, scenes,
                    {"schema": "maestro.orchestration_dataset",
                     "base_file_sha256": {"decisions.jsonl": "fake"}},
                ),
            ), patch("train_maestro.data.prepare_grpo.verify_private_context",
                     return_value={"file_sha256": {}}), patch(
                "train_maestro.data.prepare_grpo.validate_selected_claims"
            ):
                summary = prepare(
                    source_dir=source, output_dir=output,
                    reward_mode="global", dry_run=True,
                )
            self.assertEqual(summary["schema"], "maestro.stage2_grpo_prepared.v3")
            self.assertEqual(summary["decision_source"], "untrusted")
            self.assertEqual(sum(summary["counts"].values()), 4)
            self.assertFalse(output.exists())


    def test_parquet_round_trip_from_audited_unified_files(self):
        """Real canonical JSONL -> GRPO Parquet -> private state join."""
        import json
        import pyarrow.parquet as pq
        from environment.data_export.source_io import digest
        from train_maestro.policy.grpo_runtime import load_dataset_rows
        from train_maestro.policy.trl_reward_adapter import (
            load_private_states, select_scorable_rows,
        )

        scenes = ["scene_A", "scene_B", "scene_C", "scene_D"]
        decisions = [decision(scene, 2) for scene in scenes]
        labels = [teacher(row) for row in decisions]
        cases = []
        for row in decisions:
            scene = row["scene_id"]
            cases.append({
                "case_id": "clean:" + scene, "scene_id": scene, "kind": "clean",
            })
            cases.append({
                "case_id": row["case_id"], "scene_id": scene,
                "kind": "fault_injected",
                "recovery": {"decision_accepted": True,
                             "globally_recovered": None},
                "fault": {"atoms": [{"kind": "fabricated_claim"}]},
            })
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "unified"
            (base / "private").mkdir(parents=True)
            for name, items in (
                ("cases.jsonl", cases),
                ("decisions.jsonl", decisions),
                ("private/decision_labels.jsonl", labels),
            ):
                (base / name).write_text(
                    "".join(json.dumps(item) + "\n" for item in items),
                    encoding="utf-8",
                )
            from environment.data_export.private_context import publish_private_context
            claim_path = root / "stage4_claims.jsonl"
            claim_records = [{
                "schema": "claim_source_dependency",
                "private_only": True,
                "task_id": row["scene_id"],
                "round_sample_id": row["case_id"],
                "main_can_act_from_round": row["decision_round"],
                "claim_nodes": [],
                "claim_states": {},
            } for row in decisions]
            claim_path.write_text(
                "".join(json.dumps(row) + "\n" for row in claim_records),
                encoding="utf-8",
            )
            source_manifest = {
                "schema": "maestro.orchestration_dataset",
                "base_file_sha256": {
                    name: digest(base / name)
                    for name in ("cases.jsonl", "decisions.jsonl",
                                 "private/decision_labels.jsonl")
                },
            }
            world = {
                name: {
                    "task_id": name, "question": "Question",
                    "macro_graph": {"tasks": [{"task_id": "A", "depends_on": []}]},
                    "world": {"sources": {}},
                }
                for name in scenes
            }
            publish_private_context(
                base, scenes=world, decisions=decisions,
                claim_path=claim_path, manifest=source_manifest,
            )
            (base / "manifest.json").write_text(
                json.dumps(source_manifest), encoding="utf-8",
            )
            # Neither source Stage1 nor Stage4 files are needed after export.
            claim_path.unlink()
            output = root / "prepared"
            arguments = {"source_dir": base, "output_dir": output,
                         "reward_mode": "global"}
            # The minimal fixture has real reward/claim sidecars but no
            # production Case/Pair/Thinking layout. Assert the strict loader
            # rejects it, then test conversion under the generic record audit.
            with self.assertRaisesRegex(ValueError, "current_case_layout"):
                prepare(**arguments)
            from environment.data_export.audit import audit_output
            def audit_fixture(root, *, verify_manifest, require_production, progress):
                self.assertTrue(require_production)
                return audit_output(root, verify_manifest=verify_manifest, progress=progress)
            guard = patch("train_maestro.data.prepare_grpo.audit_output",
                          side_effect=audit_fixture)
            guard.start()
            self.addCleanup(guard.stop)
            summary = prepare(**arguments)
            self.assertEqual(sum(summary["counts"].values()), 4)
            self.assertEqual(summary["private_state_rows"], 4)
            self.assertTrue((output / "private/scenes.jsonl").is_file())
            self.assertTrue((output / "private/claim_state_supervision.jsonl").is_file())
            self.assertEqual(digest(output / "private/scenes.jsonl"),
                             source_manifest["private_context"]["file_sha256"]["private/scenes.jsonl"])
            self.assertTrue(all(
                pq.read_metadata(output / (part + ".parquet")).num_rows ==
                summary["counts"][part]
                for part in ("train", "val", "test")
            ))
            private = load_private_states(
                output / "private/decision_reward_states.jsonl"
            )
            converted = load_dataset_rows(output / "train.parquet")
            compatible, report = select_scorable_rows(converted, private)
            self.assertEqual(len(compatible), summary["counts"]["train"])
            self.assertEqual(report["excluded"], {})
            from train_maestro.policy.grpo_runtime import verify_prepared_global_context
            self.assertEqual(
                verify_prepared_global_context(output / "train.parquet"),
                summary["private_context_file_sha256"],
            )
            # Upgrade existing CER text data in place; both trainers consume
            # the identical split and canonical Untrusted prompt by ID.
            from train_maestro.data import shared
            from train_maestro.evidence.data import DATA_FILES, SCHEMA as CER_SCHEMA
            cer = root / "shared"
            cer.mkdir()
            split_map = make_splits(scenes)
            groups = {part: [] for part in ("train", "val", "test")}
            for index, d in enumerate(decisions):
                part = split_map["scene_to_split"][d["scene_id"]]
                groups[part].append({"schema":CER_SCHEMA, "pair_id":f"pair-{index}",
                    "scene_id":d["scene_id"], "decision_round":d["decision_round"],
                    "sides":{"clean":{"decision_id":f"clean-{index}", "prompt":[{"role":"user","content":"Clean"}],
                                     "implication":"Clean fact", "ranking_eligible":True},
                             "untrusted":{"decision_id":d["decision_id"],"prompt":d["prompt"],
                                          "implication":"Untrusted fact","ranking_eligible":True}},
                    "audit":{"scenario":"II1"}})
            for part, items in groups.items():
                shared.write_jsonl(cer / (part + ".jsonl"), items)
            for name in DATA_FILES:
                if not (cer/name).exists():
                    (cer/name).write_text("{}")
            (cer/"splits.json").write_text(json.dumps(split_map))
            cer_summary = {"manifest_sha256":digest(base/"manifest.json")}
            (cer/"summary.json").write_text(json.dumps(cer_summary))
            (cer/"token_cache").mkdir()
            (cer/"token_cache/sentinel").write_text("preserve")
            before = {name:digest(cer/name) for name in DATA_FILES}
            with patch.object(shared, "prepare_dataset", return_value=cer_summary):
                joint = shared.prepare_shared(base, cer)
                self.assertEqual(joint["cer_pairs"], joint["grpo_samples"])
                self.assertEqual(joint["cer_only_pairs"], dict.fromkeys(groups, 0))
                self.assertEqual(joint, shared.prepare_shared(base, cer))
            self.assertEqual(before, {name:digest(cer/name) for name in DATA_FILES})
            self.assertEqual((cer/"token_cache/sentinel").read_text(),"preserve")
            self.assertFalse(list(cer.glob("*.parquet")))
            self.assertTrue(all("prompt" not in item for item in
                                shared.iter_jsonl(cer/"private/grpo_metadata.jsonl")))
            self.assertEqual(verify_prepared_global_context(cer/"train.jsonl"),
                             summary["private_context_file_sha256"])
            private = load_private_states(cer/"private/decision_reward_states.jsonl")
            for part, items in groups.items():
                converted = load_dataset_rows(cer/(part+".jsonl"))
                self.assertEqual([r["prompt"] for r in converted],
                                 [p["sides"]["untrusted"]["prompt"] for p in items])
                compatible, report = select_scorable_rows(converted, private)
                self.assertEqual(len(compatible), len(items))
                self.assertEqual(report["excluded"], {})
                self.assertTrue(all("SECRET_GOLD" not in str(r["prompt"]) for r in converted))
            bad = cer/"private/grpo_metadata.jsonl"
            saved = bad.read_bytes()
            bad.write_bytes(saved + b"\n")
            with self.assertRaisesRegex(ValueError,"checksum mismatch"):
                load_dataset_rows(cer/"train.jsonl")
            bad.write_bytes(saved)
            # Reject old mixed-source summaries and clean rows independently.
            summary_path = output / "summary.json"
            original_summary = summary_path.read_text(encoding="utf-8")
            old = {**summary, "schema": "maestro.stage2_grpo_prepared.v2"}
            summary_path.write_text(json.dumps(old), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Untrusted-only v3"):
                verify_prepared_global_context(output / "train.parquet")
            summary_path.write_text(original_summary, encoding="utf-8")
            import pyarrow as pa
            bad_rows = pq.read_table(output / "train.parquet").to_pylist()
            bad_rows[0]["data_source"] = "maestro_trusted"
            bad_path = output / "mixed.parquet"
            pq.write_table(pa.Table.from_pylist(bad_rows), bad_path)
            with self.assertRaisesRegex(ValueError, "Untrusted decisions only"):
                load_dataset_rows(bad_path)
            prepared_world = output / "private/scenes.jsonl"
            original_world = prepared_world.read_bytes()
            prepared_world.write_bytes(original_world + b"\n")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                verify_prepared_global_context(output / "train.parquet")
            prepared_world.write_bytes(original_world)
            self.assertTrue(prepare(**arguments, reuse_if_unchanged=True)["reused"])
            with self.assertRaisesRegex(FileExistsError, "different recipe"):
                prepare(**arguments, include_fallback=True)
            # Changing a frozen private World must fail, even though the
            # model-visible decision prompts are untouched.
            with (base / "private/scenes.jsonl").open("a", encoding="utf-8") as handle:
                handle.write('{"tampered":true}\n')
            with self.assertRaisesRegex(ValueError, "checksum_changed"):
                prepare(**arguments, dry_run=True)
            (base / "private/scenes.jsonl").write_text(
                (output / "private/scenes.jsonl").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            with (base / "decisions.jsonl").open("a", encoding="utf-8") as handle:
                handle.write('{"corrupted":true}\n')
            with self.assertRaisesRegex(ValueError, "checksum"):
                prepare(**arguments, dry_run=True)


if __name__ == "__main__":
    unittest.main()
