"""CPU-only contract tests for native TRL Stage2 global reward and state join."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from train_maestro.policy.trl_reward_adapter import (
    load_private_states, make_stage2_reward_function, normalize_action,
    private_sample_id, prompt_lookup, select_scorable_rows,
)
from environment.evidence_intervention.rewards.decision_reward_state import SCHEMA

def action():
    return json.dumps({
        "action": "delegate_task",
        "reasoning": "Collect the required documented evidence.",
        "params": {"tasks": [{
            "task_instruction": "Retrieve project_id from source_A.",
            "context": "Needed for the user question.",
            "model": "model_1", "tools": ["GoogleSearchAction"],
        }]},
    })


def record():
    return {
        "prompt": "Question and visible Sub-Agent evidence ONLY.",
        "reference_action": {"private_teacher": "DO NOT SEND"},
        "decision_state": {
            "schema": SCHEMA, "scorable": True, "can_complete": False,
            "max_parallel_tasks": 4,
            "secret_oracle": "DO NOT SEND",
            "actionable": [{
                "task_id": "A", "operation": "retrieve_required_evidence",
                "kind": "new", "target_fields": ["project_id"],
                "source_ids": ["source_A"], "known_identifiers": [],
                "required_parent_fields": {}, "depends_on": [],
                "descendants": [], "tools": ["GoogleSearchAction"],
                "model": "model_1", "priority": 0.67,
                "evidence_units": ["A::project_id"],
            }],
        },
    }





SAMPLE = "scene_A-fork-round-02-decision-round-03"
VISIBLE = "O1 Question: verify project status from visible reports."
PRIVATE_SECRET = "PRIVATE_ORACLE_NEVER_SEND"


def state():
    item = record()["decision_state"]
    item["decision_round"] = 3
    item["private_secret"] = PRIVATE_SECRET
    return item


def row(sample_id=SAMPLE):
    return {
        "prompt": [{"role": "user", "content": VISIBLE}],
        "data_source": "maestro_goal_disrupting",
        "ground_truth": "secret gold answer",
        "extra_info_json": json.dumps({
            "sample_id": sample_id, "has_expert": True,
            "expert_params": {"secret": PRIVATE_SECRET},
        }),
    }


def entry(sample_id="scene_A-fork-round-02", scorable=True):
    s = state()
    s["scorable"] = scorable
    return {
        "task_id": "scene_A", "round_sample_id": sample_id,
        "decision_round": 3, "state": s, "private_only": True,
    }


class Stage2StateJoinTests(unittest.TestCase):
    def test_stable_id_reconstructs_exporter_key(self):
        self.assertEqual(private_sample_id(entry()), SAMPLE)
        self.assertEqual(private_sample_id(entry("scene_A-fork-round-04")),
                         "scene_A-fork-round-04-decision-round-03")

    def test_exact_alignment_and_filter_without_private_leak(self):
        states = {
            SAMPLE: state(),
            "scene_A-fork-round-04-decision-round-03": {
                **state(), "scorable": False,
            },
        }
        rows = [
            row(SAMPLE),
            row("scene_A-fork-round-04-decision-round-03"),
            row("scene_A-fork-round-05-decision-round-03"),
        ]
        selected, report = select_scorable_rows(rows, states)
        self.assertEqual(len(selected), 1)
        self.assertEqual(report["excluded"], {
            "unscorable_private_state": 1, "missing_private_state": 1,
        })
        self.assertNotIn(PRIVATE_SECRET, str(selected[0]["prompt"]))
        self.assertEqual(prompt_lookup(selected), {SAMPLE: VISIBLE})

    def test_fail_closed_on_unmatched_rows(self):
        with self.assertRaisesRegex(ValueError, "No aligned scorable"):
            select_scorable_rows([row()], {})
        with self.assertRaisesRegex(ValueError, "Duplicate Stage2"):
            select_scorable_rows([row(), row()], {SAMPLE: state()})

    def test_loading_private_snapshot_checks_schema_and_round(self):
        with TemporaryDirectory() as root:
            p = Path(root) / "states.jsonl"
            p.write_text(json.dumps(entry()) + "\n", encoding="utf-8")
            loaded = load_private_states(p)
            self.assertEqual(list(loaded), [SAMPLE])
            bad = entry()
            bad["state"]["decision_round"] = 4
            p.write_text(json.dumps(bad) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "mismatched decision round"):
                load_private_states(p)
            p.write_text(json.dumps(entry()) + "\n" + json.dumps(entry()) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate private"):
                load_private_states(p)


class Stage2JSONNormalizationTests(unittest.TestCase):
    def test_qwen_think_and_code_fences_keep_exactly_one_action(self):
        valid = action()
        for text in (
            valid,
            "<think>Analyze source conflicts, then delegate.</think>\n" + valid,
            "<think>Think about \\n braces { in text.</think>\n```json\n" + valid + "\n```",
        ):
            parsed, transformed = normalize_action(text)
            self.assertEqual(json.loads(parsed), json.loads(valid))
        self.assertFalse(normalize_action(valid)[1])
        self.assertTrue(normalize_action("<think>Reasoning</think>\n" + valid)[1])

    def test_multiple_json_and_unfinished_thinking_are_never_rescued(self):
        sample = action()
        invalid = [
            "<think>unfinished" + sample,
            sample + "\n" + sample,
            "Answer: " + sample,
            "<think>Good</think>\n" + sample + "\nAnother action",
        ]
        for text in invalid:
            with self.subTest(raw=text[:30]):
                result, stripped = normalize_action(text)
                self.assertFalse(stripped)
                with self.assertRaises(json.JSONDecodeError):
                    json.loads(result)


class Stage2TRLRewardTests(unittest.TestCase):
    def test_invalid_actions_skip_judge_and_preserve_order(self):
        from train_maestro.policy.global_judge_context import SCHEMA as CONTEXT_SCHEMA
        class FakeJudge:
            def __init__(self):
                self.calls = []
            def score_many(self, prompt, candidates):
                self.calls.append((prompt, candidates))
                return [{"reward": .7, "dimensions": {}, "severity": "none"} for _ in candidates]
        judge = FakeJudge()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "rewards.jsonl"
            fn = make_stage2_reward_function(
                private_states={SAMPLE: state()}, prompts={SAMPLE: VISIBLE},
                global_contexts={SAMPLE: {"schema": CONTEXT_SCHEMA}},
                judge=judge, num_generations=2, diagnostics_path=path,
            )
            scores = fn(completions=["bad", action(), action(), "{}"],
                        data_source=["maestro"]*4, ground_truth=["PRIVATE GOLD"]*4,
                        extra_info_json=[row()["extra_info_json"]]*4)
            self.assertEqual(scores, [-1, .7, .7, -1])
            records = [json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual([r["candidate_index"] for r in records], [0, 1, 0, 1])
            self.assertEqual([r["format_reward"] for r in records], [0, 1, 1, 0])
            self.assertNotIn(PRIVATE_SECRET, str(judge.calls))
            self.assertNotIn("PRIVATE GOLD", str(judge.calls))
            with self.assertRaisesRegex(ValueError, "Mixed Stage4"):
                fn(completions=[action(), action()], data_source=["maestro"]*2,
                   ground_truth=["x"]*2, extra_info_json=[
                       row()["extra_info_json"], row("other")["extra_info_json"]])

    def test_judge_failure_does_not_invent_reward(self):
        from train_maestro.policy.global_judge_context import SCHEMA as CONTEXT_SCHEMA
        class FailingJudge:
            def score_many(self, prompt, candidates):
                raise RuntimeError("provider unavailable")
        fn = make_stage2_reward_function(
            private_states={SAMPLE: state()}, prompts={SAMPLE: VISIBLE},
            global_contexts={SAMPLE: {"schema": CONTEXT_SCHEMA}},
            judge=FailingJudge(), num_generations=2)
        with self.assertRaisesRegex(RuntimeError, "provider unavailable"):
            fn(completions=[action(), "bad"], data_source=["maestro"]*2,
               ground_truth=["x"]*2, extra_info_json=[row()["extra_info_json"]]*2)


if __name__ == "__main__":
    unittest.main()
