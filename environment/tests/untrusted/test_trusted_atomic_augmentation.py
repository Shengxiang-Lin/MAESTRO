"""Trusted atomic variants share the canonical prefix with fault forks."""
from copy import deepcopy
import json
import unittest

from environment.generate_question.planning.task_plan import make_spec
from environment.generate_question.authoring.question import reference_question
from environment.generate_question.auditing.quality import compile_and_validate
from environment.tests.question.test_question_generation import fixture
from environment.trusted.subagent.realize import realize_scene
from environment.trusted.subagent.visible_evidence import compact_event_clause
from environment.trusted.main.trajectory_builder import build_episode
from environment.benign.atomic_evidence import apply_intervention, event_interventions
from environment.benign.generate import enumerate_candidates, _received
from environment.untrusted.reporting.surface import render_records
from environment.untrusted.inspection.visible_claim_extraction import extract_visible_claims
from environment.untrusted.rewards.decision_reward_state import capture_decision_state
from environment.trusted.main.prompt_renderer import source_catalog


class TrustedAtomicAugmentationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        for ordinal in range(40):
            try:
                spec = make_spec(fixture(), seed=17, ordinal=ordinal)
                if spec["macro_plan"]["mode"] != "event":
                    continue
                cls.scene = compile_and_validate(spec, reference_question(spec))
            except ValueError:
                continue
            break
        else:
            raise AssertionError("no_compact_event_scene")
        cls.oracle = {r["macro_task_id"]: r for r in realize_scene(cls.scene)["macro_tasks"]}
        cls.reports = []
        for record in cls.oracle.values():
            claim = record.get("compact_event_claim")
            cls.reports.append({**deepcopy(record),
                "finish_result": {"status": "done",
                    "result": render_records(record["answer_with_provenance"]),
                    "summary": "Retrieved the requested records."
                               + (" " + compact_event_clause(claim) if claim else "")},
                "report_authoring": {"status": "accepted"}})
        cls.episode, cls.turns, _, status = build_episode(cls.scene, cls.reports)
        if status["status"] != "accepted":
            raise AssertionError(status)
        cls.candidates, cls.states = enumerate_candidates(
            cls.scene, cls.episode, cls.reports, cls.turns, model_alias="model_1")

    def test_atomic_add_and_remove_preserve_result_and_reference(self):
        self.assertEqual({c["intervention"]["operation"] for c in self.candidates},
                         {"add_context_claim", "remove_redundant_support"})
        before = deepcopy(self.episode)
        for candidate in self.candidates:
            with self.subTest(operation=candidate["intervention"]["operation"]):
                rnd, tid = candidate["round"], candidate["task_id"]
                prefix = deepcopy(self.episode["trajectory"][:rnd-1])
                prior, _, _ = _received(self.scene, prefix[:-1])
                task = prior.tasks[tid]
                report = prefix[-1]["result"]["subtask_results"][candidate["slot"]]
                edited = apply_intervention(self.scene, task, self.oracle[tid], report,
                                            prior.public_reports, candidate["intervention"])
                self.assertEqual(edited["finish_result"]["result"], report["finish_result"]["result"])
                self.assertEqual(edited["finish_result"]["status"], "done")
                self.assertNotEqual(edited["finish_result"]["summary"], report["finish_result"]["summary"])
                delta = deepcopy(edited)
                delta["finish_result"]["summary"] = report["finish_result"]["summary"]
                if report.get("trace_summary") == report["finish_result"]["summary"]:
                    self.assertEqual(edited["trace_summary"], edited["finish_result"]["summary"])
                    delta["trace_summary"] = report["trace_summary"]
                self.assertEqual(delta, report)
                prefix[-1]["result"]["subtask_results"][candidate["slot"]] = edited
                self.assertEqual(prefix[:-1], self.episode["trajectory"][:rnd-2])
                state, _, _ = _received(self.scene, prefix)
                state.cross_source_checks_enabled = True
                scheduling = state.scheduling_state()
                self.assertEqual(scheduling["repair"], [])
                baseline = self.states[("clean:" + self.scene["task_id"], rnd)]
                actual = capture_decision_state(state, round_number=rnd, repairs=[],
                    ready=scheduling["ready"], blocked=scheduling["blocked"],
                    max_parallel_tasks=baseline["max_parallel_tasks"],
                    catalog=source_catalog(self.scene), model_alias="model_1",
                    event_pending=False, can_complete=False)
                self.assertEqual(actual, baseline)
                invalid = deepcopy(candidate["intervention"])
                invalid["atom"]["value"] = "invented"
                with self.assertRaisesRegex(ValueError, "not_authorized"):
                    apply_intervention(self.scene, task, self.oracle[tid], report,
                                       prior.public_reports, invalid)
                if candidate["intervention"]["operation"] == "remove_redundant_support":
                    self.assertEqual(event_interventions(self.scene, task, self.oracle[tid],
                                                        report, {}), [])
        self.assertEqual(self.episode, before)


    def test_benign_review_uses_new_prefix_and_canonical_reward(self):
        from unittest.mock import patch
        from environment.benign.generate import review_candidate
        from environment.trusted.main.action_assignment import proposed_template_action

        class PassReport:
            def complete_json(self, system, user):
                payload = json.loads(user)
                self_payload = payload["candidate"]
                assert self_payload["finish_result"]["result"] == payload["original"]["finish_result"]["result"]
                return {"verdict": "pass", "grounded": True,
                        "answer_scope_preserved": True, "evidence_scope_respected": True,
                        "natural": True}

        def author_action(*, assignments, **kwargs):
            return proposed_template_action(assignments), {
                "status": "accepted", "mode": "llm_reviewed_contract_frozen"}

        candidate = self.candidates[0]
        before = deepcopy(self.episode)
        module = "environment.benign.generate"
        with (
            patch(module + ".author_delegate_action", side_effect=author_action),
            patch(module + ".trusted_main_reasoning_issues", return_value=[]),
            patch(module + ".check_reasoning_fidelity", return_value=[]),
        ):
            result = review_candidate(self.scene, self.episode, self.reports, self.turns,
                candidate, model_alias="model_1", sub_model="qwen3-8b", max_attempts=16,
                report_critic=PassReport(), author=object(), critic=object())
        self.assertEqual(result["status"], "reviewed", result.get("reason"))
        self.assertEqual(result["decision_effect"], "invariance_verified")
        self.assertEqual(result["label"]["reward_state"],
                         self.states[("clean:" + self.scene["task_id"], candidate["round"])])
        self.assertEqual(result["received_prefix"][:-1],
                         self.episode["trajectory"][:candidate["round"]-2])
        self.assertEqual(result["thinking"]["status"], "constructed")
        self.assertEqual(self.episode, before)
        self.assertEqual(result["decision"]["source"], "benign")
        self.assertTrue(result["claim_snapshot"]["private_only"])
        self.assertEqual(result["thinking"]["state_type"], "benign_decision")
        # Reconstruct the accepted artifact without model calls and reject
        # changed report, reward, or derived Thinking bytes.
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from environment.persistence import write_jsonl_atomic, write_json_atomic, file_digest
        from environment.supervision.publication import constructor_source_hashes
        from environment.data_export.benign import collect
        from environment.data_export.pairing import annotate_and_pair
        from environment.supervision.decisions import _build_decisions
        from environment.data_export.export import _case_for_clean
        from environment.data_export.audit import audit_dataset
        from environment.data_export.decision_supervision import build
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = {k: root / (k + ".jsonl") for k in ("scenes", "episodes", "turns", "reports")}
            for key, rows in (("scenes", [self.scene]), ("episodes", [self.episode]),
                              ("turns", self.turns), ("reports", self.reports)):
                write_jsonl_atomic(paths[key], rows)
            artifact = {"schema": "maestro.benign_atomic_augmentation", "private_only": True,
                        "input_sha256": {k: file_digest(v) for k, v in paths.items()},
                        "constructor_source_sha256": constructor_source_hashes(),
                        "summary": {"reviewed_attempts": 1, "accepted": 1},
                        "candidates": [result]}
            bank = root / "augmentation.json"
            write_json_atomic(bank, artifact)
            settings = {"model_alias": "model_1", "sub_model": "qwen3-8b", "max_attempts": 16}
            scenes = {self.scene["task_id"]: self.scene}
            opts = dict(accepted_scenes_path=paths["scenes"], episodes_path=paths["episodes"],
                        turns_path=paths["turns"], reports_path=paths["reports"],
                        scenes=scenes, clean={self.scene["task_id"]: self.episode}, settings=settings)
            with (patch(module + ".trusted_main_reasoning_issues", return_value=[]),
                  patch(module + ".check_reasoning_fidelity", return_value=[]),
                  patch(module + ".author_delegate_action", side_effect=AssertionError("no LLM in export"))):
                cases, decisions, labels, claims, thinking = collect(bank, **opts)
                original, original_labels = _build_decisions(
                    [("trusted", self.turns, settings)], scenes, set(), self.states)
                all_cases = [_case_for_clean(self.scene, self.episode)] + cases
                all_decisions, all_labels = original + decisions, original_labels + labels
                self.assertEqual(annotate_and_pair(all_cases, all_decisions), [])
                self.assertEqual(decisions[0]["sample_type"], "benign")
                self.assertEqual(decisions[0]["paired_clean_decision_id"],
                                 original[candidate["round"]-1]["decision_id"])
                self.assertEqual(audit_dataset(all_cases, all_decisions, all_labels)["source_counts"]["benign"], 1)
                supervision, _ = build(all_decisions, all_labels, [self.scene])
                self.assertEqual(supervision[-1]["state_type"], "benign_decision")
                self.assertTrue(supervision[-1]["eligible_by_deterministic_checks"])
                self.assertEqual(thinking[0]["state_type"], supervision[-1]["state_type"])
                for key in ("received_prefix", "thinking", "label"):
                    changed = deepcopy(artifact)
                    changed["candidates"][0][key] = {}
                    write_json_atomic(bank, changed)
                    with self.assertRaisesRegex(ValueError, "replay_mismatch"):
                        collect(bank, **opts)

    def test_benign_cli_has_independent_inputs_and_budget(self):
        from environment.__main__ import parser
        from environment.benign.config import load_config
        args = parser().parse_args(["generate-benign", "--canonical-dir", "canonical",
                                    "--output-dir", "benign", "--target", "12", "--workers", "16"])
        self.assertEqual(args.command, "generate-benign")
        self.assertEqual(args.target, 12)
        self.assertEqual(str(args.canonical_dir), "canonical")
        self.assertEqual(load_config()["workers"], 16)
