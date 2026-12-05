"""CPU contracts for canonical Environment -> MAESTRO GRPO conversion."""
from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from environment.data_export.splits import make_splits
from train_maestro.data.prepare_grpo import convert, prepare, sample_id


def decision(scene: str, rnd: int, *, source: str = "goal_disrupting",
             mode: str = "llm_reviewed") -> dict:
    case = f"{scene}-fork-round-02" if source == "goal_disrupting" else f"canonical:{scene}"
    did = (f"goal_disrupting:{case}:round:{rnd:02d}" if source == "goal_disrupting"
           else f"canonical:{scene}-round-{rnd:02d}")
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
    if row["source"] == "goal_disrupting":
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
        self.clean = decision("scene_A", 1, source="canonical")
        self.fault = decision("scene_A", 2)
        self.fallback = decision("scene_B", 3, mode="contract_frozen")
        self.other = decision("scene_C", 2)
        self.decisions = [self.clean, self.fault, self.fallback, self.other]
        self.teachers = {row["decision_id"]: teacher(row) for row in self.decisions}
        self.splits = {"scene_A": "train", "scene_B": "val", "scene_C": "test"}

    def test_sampled_training_subset_keeps_exact_private_reward_join(self):
        from environment.data_export.identity import intervention_decision_id

        decisions = [self.clean, self.other]
        for source in ("goal_preserving", "goal_disrupting"):
            for i in range(6):
                row = decision("scene_A", i + 2)
                cid = f"scene_A-{source}-{i}"
                phase = source
                row.update(source=source, case_id=cid, decision_id=intervention_decision_id(phase, cid, i + 2),
                           prompt=[{"role":"user","content":f"Visible {source} variant {i}"}])
                decisions.append(row)
        teachers = {}
        for row in decisions:
            label = teacher(row)
            if row["source"] == "goal_preserving":
                label["reward_state"] = {"scorable":True,"decision_round":row["decision_round"]}
            teachers[row["decision_id"]] = label
        rows, states, quality = convert(decisions, teachers, self.splits,
                                       train_fraction=.5, sampling_seed=29)
        self.assertEqual(quality["selected_counts"], {"train":6,"val":0,"test":1})
        self.assertEqual(quality["sampling"]["selected_by_split_and_source"]["train"],
                         {"goal_preserving":3,"goal_disrupting":3})
        self.assertEqual(quality["excluded"]["random_training_subset"],6)
        selected = {(r["extra_info"]["case_id"], r["extra_info"]["step_index"])
                    for subset in rows.values() for r in subset}
        self.assertEqual(selected, {(s["round_sample_id"],s["decision_round"]) for s in states})
        self.assertEqual(len(states),7)
        self.assertEqual(rows["test"][0]["prompt"], self.other["prompt"])

    def test_global_preserves_prompt_and_reward_state_join(self):
        rows, private, quality = convert(
            self.decisions, self.teachers, self.splits, reward_mode="global",
        )
        self.assertEqual(quality["selected_counts"], {
            "train": 1, "val": 0, "test": 1,
        })
        self.assertEqual(quality["excluded"]["canonical_reference_only"], 1)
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
            decisions.append(decision(scene, 1, source="canonical"))
        teachers = {row["decision_id"]: teacher(row) for row in decisions}
        for row in decisions:
            if row["source"] == "canonical":
                teachers[row["decision_id"]]["reward_state"] = {
                    "schema": "maestro.decision_reward_state.v1",
                    "scorable": True, "decision_round": 1,
                }
        rows, private, quality = convert(
            decisions, teachers, self.splits, include_fallback=True,
        )
        self.assertEqual(quality["selected_by_source"], {"goal_disrupting": 3})
        self.assertEqual(quality["excluded"]["canonical_reference_only"], 3)
        self.assertEqual(quality["selected_counts"], {"train": 1, "val": 1, "test": 1})
        self.assertEqual(len(private), 3)
        self.assertTrue(all(row["data_source"] == "maestro_goal_disrupting"
                            for subset in rows.values() for row in subset))
        self.assertTrue(all(not entry["round_sample_id"].startswith("canonical:")
                            for entry in private))

    def test_reviewed_benign_uses_same_scene_split_and_reward_contract(self):
        row = decision("scene_A", 2)
        row.update(source="goal_preserving", case_id="scene_A-benign-abc", decision_id="goal_preserving:scene_A-benign-abc:round:02",
                   prompt=[{"role": "user", "content": "Benign visible evidence"}])
        label = teacher(self.fault)
        label.update(decision_id=row["decision_id"], case_id=row["case_id"],
                     reference_action=row["reference_action"])
        rows, private, quality = convert([self.fault, row],
            {self.fault["decision_id"]: teacher(self.fault), row["decision_id"]: label}, self.splits)
        self.assertEqual(quality["selected_by_source"], {"goal_preserving": 1, "goal_disrupting": 1})
        self.assertEqual(len(rows["train"]), 2)
        self.assertEqual(rows["train"][1]["data_source"], "maestro_goal_preserving")
        self.assertEqual(rows["train"][1]["extra_info"]["source"], "goal_preserving")
        self.assertEqual(private[1]["round_sample_id"], "scene_A-benign-abc")
        from train_maestro.policy.trl_reward_adapter import private_sample_id
        from train_maestro.policy.global_judge_context import _scene_for
        from environment.data_export.identity import split_training_sample_id
        key = rows["train"][1]["extra_info"]["sample_id"]
        self.assertEqual(key, private_sample_id(private[1]))
        self.assertEqual(split_training_sample_id(key), ("scene_A-benign-abc", 2))
        self.assertEqual(_scene_for("scene_A-benign-abc", {"scene_A": {"task_id": "scene_A"}})["task_id"], "scene_A")
        self.assertEqual(rows["train"][1]["prompt"], row["prompt"])

    def test_qualified_preserving_and_disrupting_same_slot_join_separately(self):
        from environment.data_export.identity import unified_intervention_case_id
        from train_maestro.policy.trl_reward_adapter import private_sample_id
        from train_maestro.policy.global_judge_context import _scene_for
        from environment.data_export.identity import split_training_sample_id

        raw = self.fault["case_id"]
        qualified = unified_intervention_case_id("goal_preserving", raw)
        benign = {**self.fault, "source": "goal_preserving", "case_id": qualified,
                  "decision_id": f"goal_preserving:{raw}:round:02",
                  "prompt": [{"role": "user", "content": "Different preserved evidence"}],
                  "reference_action": {"action": "complete", "reasoning": "Evidence sufficient",
                                       "params": {"answer": "P1"}}}
        label = {**teacher(benign), "reward_state": {
            "scorable": True, "decision_round": 2, "can_complete": True,
            "expected_completion_answer": "P1"}}
        rows, states, _ = convert(
            [self.fault, benign],
            {self.fault["decision_id"]: teacher(self.fault), benign["decision_id"]: label},
            self.splits)
        keys = {r["extra_info"]["sample_id"] for r in rows["train"]}
        self.assertEqual(len(keys), 2)
        self.assertEqual(keys, {private_sample_id(s) for s in states})
        self.assertEqual({s["round_sample_id"] for s in states}, {raw, qualified})
        for row in rows["train"]:
            info = row["extra_info"]
            branch, rnd = split_training_sample_id(info["sample_id"])
            self.assertEqual((branch, rnd), (info["case_id"], 2))
            self.assertEqual(_scene_for(branch, {"scene_A": {"task_id": "scene_A"}})["task_id"], "scene_A")
        self.assertEqual(rows["train"][1]["prompt"], benign["prompt"])
        self.assertEqual(states[1]["state"], label["reward_state"])
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            sample_id({**benign, "decision_id": f"goal_preserving:{qualified}:round:02"})
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            sample_id({**benign, "scene_id": "scene_B"})
        with self.assertRaisesRegex(ValueError, "Invalid private reward-state identity"):
            private_sample_id({**states[1], "task_id": "scene_B"})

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

    def test_independent_grpo_includes_all_eligible_decisions(self):
        # A reviewed decision outside the former paired SFT pool must still
        # be selected independently by the GRPO converter.
        extra = decision("scene_A", 4)
        teachers = {**self.teachers, extra["decision_id"]: teacher(extra)}
        rows, states, report = convert(
            self.decisions + [extra], teachers, self.splits, reward_mode="global",
        )
        self.assertEqual(report["selected_counts"], {"train": 2, "val": 0, "test": 1})
        self.assertEqual(len(states), 3)
        self.assertEqual({r["extra_info"]["decision_id"] for r in rows["train"]},
                         {self.fault["decision_id"], extra["decision_id"]})
        self.assertTrue(all("SECRET_GOLD" not in str(r["prompt"])
                            for subset in rows.values() for r in subset))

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

    def test_private_label_identity_and_completion_are_bound(self):
        from copy import deepcopy
        for key in ("decision_id", "case_id", "scene_id"):
            wrong = teacher(self.fault)
            wrong[key] = "unrelated"
            with self.assertRaisesRegex(ValueError, "Private label mismatch"):
                convert([self.fault], {self.fault["decision_id"]: wrong}, self.splits)
        row = deepcopy(self.fault)
        cid = "scene_A-benign-completion"
        row.update(source="goal_preserving", case_id=cid, decision_id=f"goal_preserving:{cid}:round:02",
                   reference_action={"action": "complete", "reasoning": "Evidence sufficient",
                                     "params": {"answer": "P1"}})
        label = teacher(row)
        label["reward_state"] = {"scorable": True, "decision_round": 2,
                                 "can_complete": True, "expected_completion_answer": "P1"}
        rows, states, quality = convert([row], {row["decision_id"]: label}, self.splits)
        self.assertEqual(rows["train"][0]["extra_info"]["expert_answer"], "P1")
        self.assertEqual(quality["coverage"]["train"]["action"], {"complete": 1})
        self.assertEqual(states[0]["state"], label["reward_state"])
        for changes in ({"can_complete": False}, {"expected_completion_answer": "P2"}):
            bad = deepcopy(label)
            bad["reward_state"].update(changes)
            with self.assertRaisesRegex(ValueError, "Private completion contract mismatch"):
                convert([row], {row["decision_id"]: bad}, self.splits)

    def test_grpo_rejects_drifted_completion_proof_binding(self):
        from copy import deepcopy
        from environment.evidence_intervention.rewards.decision_reward_state import completion_proof_digest
        from environment.evidence_semantics.policy import SEMANTICS_VERSION
        row = deepcopy(self.fault)
        row["reference_action"] = {"action": "complete", "reasoning": "Evidence sufficient",
                                   "params": {"answer": "P1"}}
        label = teacher(row)
        proof = {"derived_answer": "P1", "completion_supported": True}
        label["reward_state"] = {
            "scorable": True, "decision_round": row["decision_round"],
            "can_complete": True, "expected_completion_answer": "P1",
            "goal_assessment": proof,
            "decision_context": {"schema": SEMANTICS_VERSION,
                                 "completion_sha256": completion_proof_digest(proof)},
        }
        _, states, _ = convert([row], {row["decision_id"]: label}, self.splits)
        self.assertEqual(states[0]["state"], label["reward_state"])
        proof["derived_answer"] = "P2"
        with self.assertRaisesRegex(ValueError, "Private completion context mismatch"):
            convert([row], {row["decision_id"]: label}, self.splits)

    def test_invalid_canonical_id_does_not_join_private_reward(self):
        broken = dict(self.fault, decision_id="goal_disrupting:wrong-case:round:02")
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            sample_id(broken)


class Stage2CanonicalPreparationTests(unittest.TestCase):
    def test_prepared_output_cannot_be_unified_ancestor_or_descendant(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "unified"
            source.mkdir()
            sentinel = source / "manifest.json"
            sentinel.write_text("frozen", encoding="utf-8")
            for target in (root, source, source / "prepared"):
                with self.assertRaisesRegex(ValueError, "output_must_not_overlap_unified"):
                    prepare(source_dir=source, output_dir=target, overwrite=True)
            self.assertEqual(sentinel.read_text(), "frozen")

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
            ), patch("train_maestro.data.prepare_grpo.audit_workproducts", return_value={}):
                summary = prepare(
                    source_dir=source, output_dir=output,
                    reward_mode="global", dry_run=True,
                )
            self.assertEqual(summary["schema"], "maestro.stage2_grpo_prepared.v3")
            self.assertEqual(summary["decision_sources"], ["goal_disrupting"])
            self.assertEqual(summary["scene_split"], make_splits(scenes, seed=17))
            # Equality of Python values alone is insufficient: warm-start
            # checks the exact split file digest.
            import json
            self.assertEqual(json.dumps(summary["scene_split"], indent=2),
                             json.dumps(make_splits(scenes, seed=17), indent=2))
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
                "case_id": "canonical:" + scene, "scene_id": scene, "source": "canonical",
            })
            cases.append({
                "case_id": row["case_id"], "scene_id": scene,
                "source": "goal_disrupting",
                "recovery": {"decision_accepted": True},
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
            from environment.data_export.evidence_context import TRUSTED, UNTRUSTED, SCHEMA
            evidence = {
                TRUSTED: [{"scene_task_id": sid, "macro_task_id": "A",
                           "output_schema": [], "depends_on": [], "authorized_source_ids": [],
                           "private_only": True} for sid in scenes],
                UNTRUSTED: [{"decision_id": d["decision_id"], "scene_id": d["scene_id"],
                             "case_id": d["case_id"], "decision_round": d["decision_round"],
                             "observed_round": 1, "macro_task_id": "A", "attempt_version": 1,
                             "used_parent_versions": {}, "available_fields": [],
                             "missing_fields": [], "rows": [], "private_only": True}
                            for d in decisions],
            }
            for name, records in evidence.items():
                (base / name).write_text("".join(json.dumps(x)+"\n" for x in records))
            source_manifest["evidence_context"] = {
                "schema": SCHEMA, "file_sha256": {n: digest(base/n) for n in evidence},
                "trusted_reports": len(scenes), "untrusted_attempts": len(decisions),
            }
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
            self.assertEqual(summary["workproduct_audit"]["counts"]["selected_attempts"], 4)
            self.assertEqual(summary["workproduct_audit"]["trusted_contracts_verified"], 4)
            from train_maestro.policy.grpo_runtime import verify_workproduct_audit
            self.assertEqual(verify_workproduct_audit(output / "train.parquet"), summary["workproduct_audit"])
            self.assertNotIn("private_only", str(summary["workproduct_audit"]))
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
            # Stage2 no longer projects rows from a Stage1 SFT JSONL.
            with self.assertRaisesRegex(ValueError, "independent GRPO Parquet"):
                load_dataset_rows(output / "train.jsonl")
            # Reject old mixed-source summaries and clean rows independently.
            summary_path = output / "summary.json"
            original_summary = summary_path.read_text(encoding="utf-8")
            without_audit = {k: v for k, v in summary.items() if k != "workproduct_audit"}
            summary_path.write_text(json.dumps(without_audit), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Missing new WorkProduct audit"):
                verify_workproduct_audit(output / "train.parquet")
            summary_path.write_text(original_summary, encoding="utf-8")
            old = {**summary, "schema": "maestro.stage2_grpo_prepared.v2"}
            summary_path.write_text(json.dumps(old), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "declare current intervention sources"):
                verify_prepared_global_context(output / "train.parquet")
            summary_path.write_text(original_summary, encoding="utf-8")
            import pyarrow as pa
            bad_rows = pq.read_table(output / "train.parquet").to_pylist()
            bad_rows[0]["data_source"] = "maestro_canonical"
            bad_path = output / "mixed.parquet"
            pq.write_table(pa.Table.from_pylist(bad_rows), bad_path)
            with self.assertRaisesRegex(ValueError, "goal-preserving or goal-disrupting decisions"):
                load_dataset_rows(bad_path)
            mismatched = pq.read_table(output / "train.parquet").to_pylist()
            mismatched[0]["extra_info"]["source"] = "goal_preserving"
            pq.write_table(pa.Table.from_pylist(mismatched), bad_path)
            with self.assertRaisesRegex(ValueError, "goal-preserving or goal-disrupting decisions"):
                load_dataset_rows(bad_path)
            legacy_rows = pq.read_table(output / "train.parquet").to_pylist()
            legacy_rows[0]["extra_info"]["decision_id"] = "untrusted:retired:round:02"
            pq.write_table(pa.Table.from_pylist(legacy_rows), bad_path)
            with self.assertRaisesRegex(ValueError, "goal-preserving or goal-disrupting decisions"):
                load_dataset_rows(bad_path)
            prepared_world = output / "private/scenes.jsonl"
            original_world = prepared_world.read_bytes()
            prepared_world.write_bytes(original_world + b"\n")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                verify_prepared_global_context(output / "train.parquet")
            prepared_world.write_bytes(original_world)
            self.assertTrue(prepare(**arguments, reuse_if_unchanged=True)["reused"])
            self.assertIn("train.parquet", summary["file_sha256"])
            prepared_world.write_bytes(original_world + b"\n")
            with self.assertRaisesRegex(FileExistsError, "different recipe"):
                prepare(**arguments, reuse_if_unchanged=True)
            prepared_world.write_bytes(original_world)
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
