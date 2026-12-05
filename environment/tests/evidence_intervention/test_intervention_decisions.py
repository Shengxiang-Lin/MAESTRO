"""Round-local Main decision publication and anti-oracle regressions."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest
import yaml

from environment.evidence_intervention.runtime.faults import Fault
from environment.evidence_intervention.generate_interventions import generate_interventions
from environment.evidence_intervention.config import generate_from_config
from environment.evidence_intervention.trajectory_builder import build_faulted_decision
from environment.evidence_intervention.reporting.review import author_branch_reports
from environment.evidence_intervention.review_pipeline import author_branch_main
from environment.evidence_intervention.scenario.single_turn_selection import (
    select_single_turn_candidates, coordination_pattern, evidence_relation,
)
from environment.tests.task_fixtures import canonical_sample
from environment.trajectory_synthesis.main.trajectory_builder import (
    build_canonical_episode, clean_reference_identity, _strict_reports,
)
from environment.trajectory_synthesis.subagent.report.surface import reviewed_public_view


class SingleTurnBranchTests(unittest.TestCase):
    def test_main_checkpoint_restoration_is_shared_and_isolated(self):
        from environment.evidence_intervention.review_pipeline import _restore_main_checkpoint

        for kind, error in (("delegate", "dispatch"), ("complete", "completion")):
            with self.subTest(kind=kind):
                row = {"ordinal": 1, "round": 3, "kind": kind,
                       "prompt_sha256": "frozen",
                       "action": {"params": {"answer": "original"}},
                       "authoring": {"mode": "reviewed"}}
                args = {"ordinal": 1, "round_number": 3, "kind": kind,
                        "prompt_sha256": "frozen"}
                action, status = _restore_main_checkpoint([row], **args)
                action["params"]["answer"] = "mutated"
                status["mode"] = "mutated"
                self.assertEqual(row["action"]["params"]["answer"], "original")
                self.assertEqual(row["authoring"]["mode"], "reviewed")
                self.assertIsNone(_restore_main_checkpoint([], **args))
                for key, bad in (("ordinal", 2), ("round", 4),
                                 ("kind", "other"), ("prompt_sha256", "changed")):
                    with self.subTest(key=key):
                        with self.assertRaisesRegex(ValueError, f"checkpoint_{error}_drift"):
                            _restore_main_checkpoint([dict(row, **{key: bad})], **args)
                rejected = dict(row, action=None)
                self.assertEqual(_restore_main_checkpoint([rejected], **args),
                                 (None, row["authoring"]))

    @classmethod
    def setUpClass(cls):
        cls.scene, cls.reports, cls.clean = canonical_sample(0)

    def test_intervention_rejects_missing_or_retired_tool_contract(self):
        from unittest.mock import patch
        from environment.evidence_intervention.decision_reward_replay import replay_reviewed_witness

        task = self.scene["macro_graph"]["reference_waves"][0][0]
        for version in (None, "retired.execution_tools"):
            with self.subTest(version=version):
                scene = deepcopy(self.scene)
                if version is None:
                    scene["problem_spec"].pop("evidence_tool_contract_version")
                else:
                    scene["problem_spec"]["evidence_tool_contract_version"] = version
                with patch("environment.evidence_intervention.trajectory_builder._replay_latest_feedback") as replay:
                    with self.assertRaisesRegex(ValueError, "evidence_tool_contract_version_mismatch"):
                        build_faulted_decision(
                            scene, self.reports, self.clean, branch_round=2,
                            faults=[Fault(task, "missing")],
                        )
                    replay.assert_not_called()
                with patch("environment.evidence_intervention.review_pipeline.refresh_received_decision") as refresh:
                    with self.assertRaisesRegex(ValueError, "evidence_tool_contract_version_mismatch"):
                        author_branch_main(scene, {}, {}, author=object(), critic=object())
                    refresh.assert_not_called()
                with patch("environment.evidence_intervention.decision_reward_replay._replay_received_witness") as replay:
                    with self.assertRaisesRegex(ValueError, "evidence_tool_contract_version_mismatch"):
                        replay_reviewed_witness(scene, {}, {}, selected_realization={}, model_alias="model_1")
                    replay.assert_not_called()

    def test_clean_identity_uses_same_public_view_for_direct_and_cached_forks(self):
        reports = deepcopy(self.reports)
        reports[0]["finish_result"]["summary"] = (
            "This macro returned the observed result."
        )
        before = deepcopy(reports)
        clean, _, _, status = build_canonical_episode(self.scene, reports)
        self.assertEqual(status["status"], "accepted")
        raw = _strict_reports(self.scene, reports)
        public = {tid: reviewed_public_view(row) for tid, row in raw.items()}
        self.assertNotEqual(raw, public)
        self.assertEqual(reports, before)
        identity = clean_reference_identity(self.scene, raw)
        self.assertEqual(set(identity), {"clean_reference_id", "world_sha256",
                                         "macro_graph_sha256", "reviewed_subagent_reports_sha256"})
        self.assertEqual(identity, clean_reference_identity(self.scene, public))
        self.assertEqual(identity, status["clean_reference_identity"])
        self.assertEqual(identity["clean_reference_id"], clean["clean_reference_id"])
        task = self.scene["macro_graph"]["reference_waves"][0][0]
        for cached in (None, (raw, identity)):
            _, _, audit = build_faulted_decision(
                self.scene, reports, clean, branch_round=2,
                faults=[Fault(task, "missing")], validated_reference=cached,
            )
            self.assertEqual(audit["outcome"], "single_turn_planned")
            self.assertEqual(audit["clean_reference_identity"], identity)
        self.assertEqual(reports, before)
        # Actual evidence or claim changes remain distinguishable.
        for field in ("result", "summary"):
            changed = deepcopy(raw)
            changed[task]["finish_result"][field] += " Additional claim 999."
            self.assertNotEqual(
                clean_reference_identity(self.scene, changed), identity,
            )
        changed_scene = deepcopy(self.scene)
        changed_scene["world"]["test_identity_marker"] = "changed"
        self.assertNotEqual(
            clean_reference_identity(changed_scene, raw), identity,
        )
        invalid = {**clean, "clean_reference_id": "clean-invalid"}
        with self.assertRaisesRegex(ValueError, "untrusted_clean_reference_fingerprint_mismatch"):
            build_faulted_decision(self.scene, reports, invalid, branch_round=2,
                         faults=[Fault(task, "missing")])

    def test_fork_emits_one_main_decision_without_executing_future_reports(self):
        task = self.scene["macro_graph"]["reference_waves"][0][0]
        episode, turns, audit = build_faulted_decision(
            self.scene, self.reports, self.clean, branch_round=2,
            faults=[Fault(task, "missing")],
        )
        self.assertEqual(audit["outcome"], "single_turn_planned")
        self.assertEqual(audit["decision_unit"], "single_turn")
        self.assertEqual(len(turns), 1)
        self.assertEqual(turns[0]["round"], 2)
        self.assertEqual(len(audit["evidence_plan"]), 1)
        self.assertTrue(audit["parallel_batches_verified"])
        self.assertIn("no result", turns[0]["input"]["subtask_history"])
        self.assertEqual(len(audit["runtime"]["attempt_versions"][task]), 1)
        self.assertEqual(len(episode["trajectory"]), 2)
        current = episode["trajectory"][-1]
        self.assertEqual(current["action"], "delegate_task")
        self.assertTrue(current["result"]["pending"])
        self.assertEqual(current["result"]["subtask_results"], [])
        self.assertNotIn("recovered", episode)

    def test_real_discovery_retrieval_fault_has_public_filter_witness(self):
        # Select by the actual delivered discovery slot, rather than by the
        # first task of a historical fixture. The witness must still follow
        # from the executed filters and public report, not the hidden Gold.
        from environment.evidence_intervention.scenario.observable_scenarios import feasible_fault_targets

        for ordinal in range(10):
            scene, reports, clean = canonical_sample(ordinal)
            tasks = {task["task_id"]: task for task in scene["macro_graph"]["tasks"]}
            waves = scene["macro_graph"]["reference_waves"]
            for wave_index, step in enumerate(clean["trajectory"][:-1]):
                self.assertEqual(step["action"], "delegate_task")
                incoming = waves[wave_index]
                branch_round = wave_index + 2
                eligible = feasible_fault_targets(
                    scene, {"incoming_task_ids": incoming, "branch_round": branch_round},
                    kinds=["wrong_retrieval"], base_episode=clean,
                )
                discovery = [
                    tid for _, tid, kind in eligible
                    if kind == "wrong_retrieval" and tasks[tid]["macro_role"] == "discovery"
                ]
                if not discovery:
                    continue
                task = discovery[0]
                _, _, audit = build_faulted_decision(
                    scene, reports, clean, branch_round=branch_round,
                    faults=[Fault(task, "wrong",
                                  atom_kind="wrong_retrieval", variant_index=0)],
                )
                self.assertEqual(audit["outcome"], "single_turn_planned")
                self.assertTrue(any(
                    issue.get("kind") == "scope_constraint_mismatch"
                    for snapshot in audit.get("observable_issue_snapshots", [])
                    for issue in snapshot.get("issues", [])
                ))
                return
        self.fail("No delivered discovery slot supports a native retrieval perturbation")

    def test_original_prior_clean_dispatches_and_reports_are_unchanged(self):
        target = self.scene["macro_graph"]["reference_waves"][1][0]
        episode, _, audit = build_faulted_decision(
            self.scene, self.reports, self.clean, branch_round=3,
            faults=[Fault(target, "missing")],
        )
        self.assertTrue(audit["trusted_prior_history_preserved"])
        assert episode["trajectory"]
        original = self.clean["trajectory"][0]
        previous = episode["trajectory"][0]
        self.assertEqual(original["params"], previous["params"])
        self.assertEqual(
            [r.get("finish_result") for r in
             original["result"]["subtask_results"]],
            [r.get("finish_result") for r in
             previous["result"]["subtask_results"]],
        )

    def test_trusted_scope_conflict_uses_public_explicit_binding(self):
        from environment.evidence_intervention.canonical_prefix import canonical_scope_conflict
        assignment={"task_instruction":"Join with the previously returned project_id 'PRJ-81A5433087FF' using project_id = project_id."}
        report={"finish_result":{"summary":"Mapped this dossier to project PRJ-121970A2D243 via the event ledger."},
                "trace_summary":"Identified a match linked to project PRJ-121970A2D243."}
        self.assertTrue(canonical_scope_conflict(assignment,report))
        report["trace_summary"]="Compared another project PRJ-121970A2D243."
        self.assertFalse(canonical_scope_conflict(assignment,report))
        report["finish_result"]["summary"]="Mapped this dossier to project PRJ-81A5433087FF."
        self.assertFalse(canonical_scope_conflict(assignment,report))

    def test_cardinality_native_replay_and_publication(self):
        # Build a genuine current Question scene with a scalar count goal,
        # then use the audited public ledger/assignment surface.
        from collections import Counter
        from environment.tests.task_fixtures import current_scene, canonical_reviewed_rows
        from environment.evidence_intervention.inspection.cardinality import cardinality_contract
        from environment.evidence_intervention.scenario.observable_scenarios import (
            feasible_fault_targets, classify_observable_scenario,
        )
        from environment.evidence_intervention.scenario.single_turn_selection import current_public_witness
        from environment.evidence_intervention.decision_reward_replay import replay_reward_states
        rejected = Counter()
        for ordinal in range(120):
            scene = current_scene(ordinal)
            tasks = {t["task_id"]: t for t in scene["macro_graph"]["tasks"]}
            candidates = [(tid, cardinality_contract(t)) for tid, t in tasks.items()]
            found = next(((tid, c) for tid, c in candidates
                          if c and c["key"] == "answer"
                          and "ExecuteCodeAction" in tasks[tid]["required_tools"]), None)
            if found is None:
                continue
            tid, contract = found
            ledger_id = contract["ledger_task"]
            reports = canonical_reviewed_rows(scene)
            for row in reports:
                if row["macro_task_id"] == ledger_id:
                    ledger = [r["values"] for r in row["answer_with_provenance"]]
                    entity = ledger[0]["entity_final"]
                    row["finish_result"]["result"] = (
                        str(len(ledger)) + " observation records match " + entity + ": "
                        + ", ".join(r["observation_id"] + " (" + str(r["observation_year"]) + ")"
                                    for r in ledger)
                    )
                elif row["macro_task_id"] == tid:
                    row["finish_result"]["result"] = str(
                        row["answer_with_provenance"][0]["values"]["answer"])
                row["finish_result"]["summary"] = "Returned the requested evidence."
                row["trace_summary"]["narrative"] = "Processed the requested records."
            clean, _, audits, status = build_canonical_episode(scene, reports)
            if status["status"] != "accepted":
                rejected[status.get("cause", "canonical_rejected")] += 1
                continue
            waves = [a["newly_delivered_macro_ids"] for a in audits
                     if a["action"] == "delegate_task"]
            wave = next((i for i, w in enumerate(waves) if tid in w), None)
            if wave is None:
                rejected["specialist_not_delivered"] += 1
                continue
            break
        else:
            self.fail(f"No admitted specialist cardinality fixture: {dict(rejected)}")
        self.assertFalse(status["main_local_goal_resolution"])
        step = next(s for s in clean["trajectory"] if s["attempt"] == wave+1)
        slot = waves[wave].index(tid)
        # Enrich the public assignment with its already-delivered entity scope.
        # Do not alter the accepted dispatch, tool routing or result.
        self.assertIn("ExecuteCodeAction", step["params"]["tasks"][slot]["tools"])
        instruction = ("Process the previously returned observation records for entity '" + entity
                       + "'. Filter observation_year at least " + str(contract["threshold"])
                       + ". Count the number of retained records and return this count as the final answer.")
        step["params"]["tasks"][slot]["task_instruction"] = instruction
        step["result"]["subtask_results"][slot]["task_instruction"] = instruction
        fork = wave+2
        self.assertIn(("II3",tid,"joint_derivation"), feasible_fault_targets(scene,
            {"branch_round":fork,"incoming_task_ids":waves[wave]}, kinds=["joint_derivation"],base_episode=clean))
        episode, _, audit = build_faulted_decision(scene,reports,clean,branch_round=fork,
            faults=[Fault(tid,"wrong",atom_kind="joint_derivation")])
        self.assertEqual(audit["outcome"],"single_turn_planned")
        issues,conflicts = current_public_witness(audit,fork)
        self.assertEqual(classify_observable_scenario(issues,conflicts)["scenario_id"],"II3")
        self.assertTrue(any(i.get("joint_relation")=="filtered_cardinality" for i in issues))
        authored, au = author_branch_reports(scene,reports,episode,audit)
        final, turns, au = author_branch_main(scene,authored,au)
        self.assertEqual(au["outcome"],"single_turn_accepted",au.get("decision_reward_replay_error"))
        self.assertEqual(len(turns),1)
        self.assertEqual(len(replay_reward_states(scene,final,au)),1)
        self.assertEqual(turns[0]["output"]["action"], "delegate_task")
        self.assertTrue(final["trajectory"][-1]["result"]["pending"])
        for original, observed in zip(clean["trajectory"][:wave],final["trajectory"][:wave]):
            self.assertEqual(original,observed)

    def test_untrusted_feedback_c_publish_one_turn_without_terminal_gold_recovery(self):
        task = self.scene["macro_graph"]["reference_waves"][0][0]
        episode, _, audit = build_faulted_decision(
            self.scene, self.reports, self.clean, branch_round=2,
            faults=[Fault(task, "missing")],
        )
        authored_episode, authored_audit = author_branch_reports(
            self.scene, self.reports, episode, audit,
        )
        final_episode, turns, final_audit = author_branch_main(
            self.scene, authored_episode, authored_audit,
        )
        self.assertEqual(final_audit["outcome"], "single_turn_accepted")
        self.assertEqual(len(turns), 1)
        self.assertEqual(final_episode["trajectory"][-1]["result"]["subtask_results"], [])
        self.assertEqual(turns[0]["round"], 2)
        self.assertIsNone(final_audit["decision_reward_replay_error"])
        self.assertEqual(len(final_audit["decision_reward_states"]), 1)


    def test_full_pipeline_publishes_each_reviewed_fork_as_exactly_one_turn(self):
        scene, current_reports, _ = canonical_sample(0)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            scenes = root / "scenes.jsonl"
            reports = root / "subtasks.jsonl"
            clean = root / "clean.jsonl"
            scenes.write_text(json.dumps(scene) + "\n")
            raw_reports = deepcopy(current_reports)
            raw_reports[0]["finish_result"]["summary"] = "This macro returned the observed result."
            public_clean, _, _, status = build_canonical_episode(scene, raw_reports, max_attempts=16)
            self.assertEqual(status["status"], "accepted")
            reports.write_text("".join(json.dumps(row) + "\n" for row in raw_reports))
            clean.write_text(json.dumps(public_clean) + "\n")
            output = root / "roundwise"
            summary = generate_interventions(
                scenes_path=scenes, reports_path=reports,
                canonical_episodes_path=clean, output_dir=output,
                max_scenes=1, branches_per_scene=1,
                atomic_fault_kinds=["no_result", "result_summary_conflict"],
                max_candidates_per_round=2, max_distractors_per_fault=1,
                target_main_turns=2, workers=1, no_progress=True,
            )
            self.assertEqual(summary["decision_unit"], "single_turn")
            capacity = json.loads((output / "capacity.json").read_text())
            self.assertEqual(capacity["phase"], "after_review")
            self.assertEqual(capacity["accepted"], summary["main_training_turns"])
            self.assertEqual(capacity["target_gap"], max(0, capacity["target"] - summary["main_training_turns"]))
            from environment.evidence_intervention.output_layout import RETIRED_SUMMARY_FIELDS
            self.assertFalse(RETIRED_SUMMARY_FIELDS & summary.keys())
            self.assertLessEqual(capacity["accepted"], capacity["capped_capacity"])
            self.assertFalse(summary["diagnostics"])
            self.assertFalse((output / "private" / "diagnostics").exists())
            self.assertFalse((output / "private" / "fault_alignment.jsonl").exists())
            self.assertNotIn("private_fault_alignment", summary)
            reviewed_audits = [entry["private_audit"] for entry in (
                json.loads(file.read_text()) for file in (output / "journal").glob("*.json")
            ) if entry.get("private_audit") is not None and entry["status"] != "not_selected_for_language_review"]
            self.assertEqual(summary["decision_reward_replay_failures"],
                             sum(bool(audit.get("decision_reward_replay_error")) for audit in reviewed_audits))
            # These are required inputs to Unified export, not optional views.
            self.assertTrue((output / "round_index.jsonl").is_file())
            for name in ("decision_reward_states.jsonl", "claim_state_supervision.jsonl"):
                self.assertTrue((output / "private" / name).is_file())
            self.assertEqual(summary["trusted_prefixes_compiled"], 1)
            self.assertEqual(summary["trusted_prefix_rejection_reasons"], {})
            self.assertGreaterEqual(summary["main_training_turns"], 1)
            self.assertEqual(summary["decision_unit"], "single_turn")
            self.assertEqual(len((output / "episodes.jsonl").read_text().splitlines()),
                             summary["main_training_turns"])
            self.assertEqual(sum(summary["published_action_types"].values()),
                             summary["main_training_turns"])
            self.assertEqual(summary[
                "published_single_turn_trusted_prior_history"
            ], {"preserved": summary["main_training_turns"]})
            self.assertEqual(
                sum(summary["published_single_turn_evidence_relations"].values()),
                summary["main_training_turns"],
            )
            self.assertEqual(
                sum(summary["published_single_turn_coordination_patterns"].values()),
                summary["main_training_turns"],
            )
            rows = [json.loads(line) for line in
                    (output / "main_turns.jsonl").read_text().splitlines()]
            episodes = [json.loads(line) for line in
                        (output / "episodes.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), len(episodes))
            claims = [json.loads(line) for line in (output / "private/claim_state_supervision.jsonl").read_text().splitlines()]
            self.assertEqual(len(claims), len(rows))
            self.assertEqual({(c["round_sample_id"], c["main_can_act_from_round"]) for c in claims},
                             {(r["round_sample_id"], r["round"]) for r in rows})
            self.assertTrue(all(ep["format"] == "maestro_untrusted_single_turn.v1"
                                and ep["trajectory"][-1]["result"]["pending"]
                                and ep["trajectory"][-1]["result"]["subtask_results"] == []
                                for ep in episodes))
            self.assertTrue(all(len([
                step for step in ep["trajectory"]
                if step["attempt"] >= ep["branch_round"]
            ]) == 1 for ep in episodes))
            for file in (output / "journal").glob("*.json"):
                entry = json.loads(file.read_text())
                if entry["status"] == "single_turn_accepted":
                    from environment.evidence_intervention.decision_reward_replay import replay_reward_states
                    audit = entry["private_audit"]
                    settings = audit["decision_reward_settings"]
                    replayed = replay_reward_states(
                        scene, entry["episode"], audit,
                        max_parallel_tasks=settings["max_parallel_tasks"],
                        max_retries=settings["max_retries"],
                        model_alias=settings["model_alias"],
                    )
                    self.assertEqual(replayed, audit["decision_reward_states"])
                if entry["status"] == "not_selected_for_language_review":
                    self.assertNotIn("private_audit", entry)
                    self.assertIsNone(entry["episode"])
                    self.assertTrue((output / entry["evidence_journal"]).is_file())
                    feedback = json.loads((output / "feedback" / "journal" / file.name).read_text())
                    self.assertEqual(feedback, entry)
            original_waves = scene["macro_graph"]["reference_waves"]
            # No fabricated source recheck, new historical Main dispatch or
            # extra Sub-Agent report in either clean or latest batch.
            for ep in episodes:
                for index, step in enumerate(ep["trajectory"][:-1]):
                    self.assertEqual(
                        len(step["params"]["tasks"]),
                        len(original_waves[index]),
                    )
            index_rows = [
                json.loads(line) for line in
                (output / "round_index.jsonl").read_text().splitlines()
            ]
            self.assertTrue(all(
                row["latest_subagent_task_ids"] ==
                original_waves[row["main_decision_round"] - 2]
                for row in index_rows
            ))


    def test_pilot_yaml_entrypoint_executes_one_turn_without_old_kwargs(self):
        """Regression for the actual -m environment YAML adapter, not only
        direct calls to generate_interventions in the other pipeline test.
        """
        scene, current_reports, current_clean = canonical_sample(0)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            bank = root / "canonical"
            (bank / "main").mkdir(parents=True)
            (bank / "subagent").mkdir()
            (bank / "summary.json").write_text(json.dumps({"status": "done"}))
            scenes = bank / "main/accepted_scenes.jsonl"
            reports = bank / "subagent/subtasks.jsonl"
            clean = bank / "main/episodes.jsonl"
            scenes.write_text(json.dumps(scene) + "\n", encoding="utf-8")
            reports.write_text(
                "".join(json.dumps(row) + "\n" for row in current_reports),
                encoding="utf-8",
            )
            clean.write_text(json.dumps(current_clean) + "\n", encoding="utf-8")

            canonical = (Path(__file__).resolve().parents[2] / "configs"
                         / "goal_disrupting.yaml")
            cfg = yaml.safe_load(canonical.read_text(encoding="utf-8"))
            cfg["input"]["canonical_dir"] = str(bank)
            cfg["generation"].update({
                "output_dir": str(root / "from-yaml"),
                "max_scenes": 1,
                "branches_per_scene": 1,
                "workers": 1,
                "mode": "template",
                "perturbation_operations": ["omission", "substitution"],
                # This tests the YAML adapter and actual accepted decisions,
                # not guaranteed yield under a two-probe exploration cap.
                "max_candidates_per_round": 48,
                "max_distractors_per_fault": 1,
                "target_main_turns": 2,
            })
            policy = cfg["generation"]
            (bank / "main/manifest.json").write_text(json.dumps({
                "max_attempts": policy["max_rounds"], "sub_model": policy["sub_model"],
                "model_alias": policy["model_alias"],
            }), encoding="utf-8")
            config_path = root / "pilot.yaml"
            config_path.write_text(
                yaml.safe_dump(cfg), encoding="utf-8",
            )
            # Capacity-only must not initialize model clients, run review,
            # or publish training artifacts, even when the YAML uses LLM mode.
            from unittest.mock import patch
            with patch("environment.authoring.clients.review_clients", side_effect=AssertionError("model client used")):
                probe = generate_from_config(config_path, mode="llm", capacity_only=True,
                                             output_dir=root / "capacity", diagnostics=True)
                repeated = generate_from_config(config_path, mode="llm", capacity_only=True,
                                                output_dir=root / "capacity", diagnostics=True)
            self.assertEqual(probe, repeated)
            self.assertEqual(probe["mode"], "capacity_only")
            self.assertEqual(probe["publication_status"], "not_published")
            self.assertEqual(probe["language_review_attempts"], 0)
            self.assertEqual(probe["main_training_turns"], 0)
            before = json.loads((root / "capacity/capacity.json").read_text())
            self.assertEqual(before["review_attempts"], 0)
            self.assertEqual(before["phase"], "before_review")
            from environment.evidence_intervention.output_layout import RETIRED_SUMMARY_FIELDS
            self.assertFalse(RETIRED_SUMMARY_FIELDS & probe.keys())
            for name in ("main_turns.jsonl", "episodes.jsonl", "feedback", "journal"):
                self.assertFalse((root / "capacity" / name).exists(), name)
            summary = generate_from_config(config_path)
            after = json.loads((root / "from-yaml/capacity.json").read_text())
            self.assertEqual(before["capped_capacity"], after["capped_capacity"])
            self.assertEqual(after["phase"], "after_review")
            self.assertFalse(RETIRED_SUMMARY_FIELDS & summary.keys())
            self.assertEqual(summary["decision_unit"], "single_turn")
            self.assertEqual(summary["impact_partition"], "goal_disrupting")
            self.assertEqual(summary["candidate_strategy"], "goal_guided_enumeration")
            self.assertIn("goal_hint_outcomes", summary)
            self.assertGreaterEqual(summary["main_training_turns"], 1)
            self.assertEqual(
                len((root / "from-yaml" / "main_turns.jsonl")
                    .read_text(encoding="utf-8").splitlines()),
                summary["main_training_turns"],
            )


def trial(i, kind="wrong_retrieval"):
    return {"index": i, "task_id": "Q", "branch_round": 2,
            "scenario_plan": {"fault_atoms": [{"kind": kind}]}}


def journal(issue="Different returned keys", *, status="single_turn_planned"):
    return {"status": status,
            "episode": {"trajectory": [{
                "attempt": 2, "action": "delegate_task",
                "params": {"tasks": [{"tools": ["GoogleSearchAction"]}]},
                "result": {"pending": True, "subtask_results": []},
            }]},
            "private_audit": {
                "parallel_batches_verified": True,
                "observable_issue_snapshots": [{
                    "decision_round": 2,
                    "issues": ([] if issue is None else [{
                        "reported_round": 1,
                        "task_id": "A",
                        "kind": "lookup_key_disagreement",
                        "evidence": issue,
                    }]),
                }],
                "runtime": {"detected_conflicts": []},
                "evidence_plan": [{
                    "evidence_requests": [{
                        "operation": "verify_conflicting_evidence",
                        "target_fields": ["entity_id"],
                    }]
                }],
            }}


class SingleTurnSelectionTests(unittest.TestCase):
    def test_selects_distinct_publicly_observable_cases_not_future_recovery(self):
        planned = [trial(i) for i in range(4)]
        results = [
            journal("Different returned keys"),
            journal("Different returned keys"),
            journal("Different returned years"),
            journal(None),
        ]
        selected, rows, stats = select_single_turn_candidates(
            planned, results, target_main_turns=3,
            max_selected_per_round=None, seed=17,
        )
        self.assertEqual(len(selected), 2)
        self.assertNotIn(3, selected)
        self.assertEqual(rows[1]["selection_reason"], "duplicate_public_issue_and_action")
        self.assertEqual(stats["single_turn_actionable"], 2)
        self.assertEqual(stats["capacity"]["capped_capacity"], 2)
        self.assertEqual(stats["capacity"]["structural_target_gap"], 1)

    def test_capacity_separates_round_limit_and_review_losses(self):
        from environment.evidence_intervention.scenario.single_turn_selection import capacity_report
        rows = [dict(candidate_index=i, candidate_rank=0, question_id="s",
                     feedback_round=2 if i < 3 else 3, realized_scenario="I1")
                for i in range(5)]
        rows.append(dict(candidate_index=5, candidate_rank=None))
        pre = capacity_report(rows, target=5, per_round_cap=2)
        self.assertEqual(pre["capped_capacity"], 4)
        self.assertEqual(pre["round_cap_loss"], 1)
        self.assertEqual(pre["structural_target_gap"], 1)
        post = capacity_report(rows, target=5, per_round_cap=2,
                               attempted={0, 1, 2, 3}, accepted={0, 3})
        self.assertEqual(post["remaining_capped_reserve"], 1)
        self.assertEqual(post["reachable_upper_bound"], 3)
        self.assertEqual(post["unavoidable_review_gap"], 1)
        self.assertEqual(post["target_gap"], 3)
        self.assertEqual(post["review_acceptance_rate"], 0.5)

    def test_realized_label_recovers_cross_target_and_valid_local_primary(self):
        plans=[{**trial(0), "target_scenario":"I2"},
               {**trial(1), "target_scenario":"I2"}]
        a=journal(None)
        a["private_audit"]["runtime"]["detected_conflicts"]=[{
            "kind":"explicit_independent_claim_disagreement","latest_round":1}]
        b=journal(None)
        b["private_audit"]["observable_issue_snapshots"][0]["issues"].extend([{
            "reported_round":1,"task_id":"A","kind":"arithmetic_inconsistency",
            "issue_type":"II3","report_scope":"inter_report","evidence":"Joint issue"},
            {"reported_round":1,"task_id":"A","kind":"intra_report_conflict",
             "issue_type":"I2","report_scope":"intra_report","evidence":"Local disagreement"}])
        chosen,rows,stats=select_single_turn_candidates(plans,[a,b],
            target_main_turns=2,max_selected_per_round=None,seed=17)
        self.assertIn(0,chosen)
        self.assertEqual(rows[0]["realized_scenario"],"II1")
        self.assertTrue(rows[0]["cross_target_realization"])
        self.assertIn(1,chosen)
        self.assertEqual(rows[1]["realized_scenario"], "I2")
        self.assertIn("II3", rows[1]["matched_scenarios"])
        self.assertEqual(stats["recovered_cross_target_candidates"],{"I2->II1":1})

    def test_context_diagnostic_distinguishes_report_and_assignment_copies(self):
        from environment.evidence_intervention.scenario.single_turn_selection import joint_accessibility
        issues=[{"task_id":"A","issue_type":"II3","calculation_operands":[319,80]}]
        step={"action":"delegate_task","attempt":1,
              "params":{"tasks":[{"task_instruction":"Compute ratio","context":"319 and 80"}]},
              "result":{"subtask_results":[{"finish_result":{"result":"4.99","summary":"Computed ratio."}}]}}
        ep={"trajectory":[step]}
        def category():
            return joint_accessibility(issues,ep,["A"],2)[0]["accessibility"]
        self.assertEqual(category(),"history_dependent_candidate")
        step["params"]["tasks"][0]["task_instruction"]="Compute ratio of 319 and 80"
        self.assertEqual(category(),"latest_prompt_accessible")
        step["params"]["tasks"][0]["task_instruction"]="Compute ratio"
        step["params"]["tasks"][0]["context"]="319"
        self.assertEqual(category(),"history_dependent_candidate")
        step["result"]["subtask_results"][0]["finish_result"]["summary"]="319 / 80 = 4.99"
        self.assertEqual(category(),"report_local")

    def test_independent_cross_source_and_same_source_are_not_conflated(self):
        independent = [{
            "kind": "explicit_independent_claim_disagreement",
            "latest_round": 1,
            "claim": {"subject": "Project-X", "attribute": "owner"},
        }]
        same_source = [{
            "kind": "cross_round_report_disagreement",
            "latest_round": 1,
            "comparison_kind": "same_query_result_set",
        }]
        self.assertEqual(
            evidence_relation([], independent),
            "independent_source_claim_conflict",
        )
        self.assertEqual(
            evidence_relation([], same_source),
            "same_source_repeated_query_conflict",
        )
        self.assertNotEqual(
            evidence_relation([], independent),
            evidence_relation([], same_source),
        )

    def test_utility_identifies_real_parallel_repair_and_continuation(self):
        plan = [{"dispatch": [{"assignment_id": "a"}, {"assignment_id": "b"}],
                 "evidence_requests": [
                     {"operation": "verify_conflicting_evidence"},
                     {"operation": "retrieve_required_evidence"},
                 ]}]
        self.assertEqual(coordination_pattern(plan)[0], "verify_and_advance")
        self.assertEqual(coordination_pattern([]), ("no_dispatch", (), 0))
        self.assertEqual(coordination_pattern([], complete=True), ("completion", (), 0))

    def test_selector_balances_relations_before_repeating_easy_variants(self):
        plans = [trial(i, "fabricated_claim") for i in range(4)]
        audits = [journal(f"local variation {i}") for i in range(3)]
        other = journal(None)
        other["private_audit"]["runtime"]["detected_conflicts"] = [{
            "kind": "explicit_independent_claim_disagreement",
            "latest_round": 1,
        }]
        audits.append(other)
        chosen, rows, stats = select_single_turn_candidates(
            plans, audits, target_main_turns=2,
            max_selected_per_round=None, seed=17,
        )
        selected_relations = {
            row["evidence_relation"] for row in rows
            if row["candidate_index"] in chosen
        }
        self.assertEqual(
            selected_relations,
            {"lookup_key_disagreement", "independent_source_claim_conflict"},
        )
        self.assertEqual(sum(stats["selected_evidence_relations"].values()), 2)

    def test_budget_one_and_missing_reports_are_separate_faults(self):
        planned = [trial(0, "no_result"), trial(1, "result_summary_conflict")]
        results = [
            journal("No result returned"),
            journal("Result and Summary disagree"),
        ]
        selected, rows, stats = select_single_turn_candidates(
            planned, results, target_main_turns=1,
            max_selected_per_round=None, seed=17,
        )
        self.assertEqual(len(selected), 1)
        self.assertEqual(stats["estimated_selected_main_turns"], 1)
        self.assertEqual(
            [r["selection_purpose"] for r in rows].count("budget_reserve"), 1
        )


if __name__ == "__main__":
    unittest.main()
