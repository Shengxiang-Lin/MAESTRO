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
from environment.trusted.atomic_evidence import apply_intervention, event_interventions
from environment.trusted.augmentation import enumerate_candidates, _received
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
