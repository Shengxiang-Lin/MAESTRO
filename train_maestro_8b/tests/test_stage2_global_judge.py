"""CPU-only regression tests: GLOBAL per-Action Judge, factual provenance and strict t-1."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from train_maestro_8b.policy.global_judge import (
    DIMENSIONS, RUBRIC_VERSION, build_global_judge_prompt,
    global_user_payload, make_global_judge, parse_global_judge_response,
)
from train_maestro_8b.policy.global_judge_context import (
    SCHEMA, build_global_context, index_claim_snapshots, load_global_contexts,
)
from train_maestro_8b.policy.trl_reward_adapter import (
    make_stage2_reward_function, o1_contract_reason,
)
from train_maestro_8b.tests.test_stage2_trl_reward import SAMPLE, VISIBLE, row, state


def scene():
    return {
        "task_id": "scene_A",
        "gold_answer": [{"status": "Approved"}],
        "public": {"available_source_descriptions": [
            {"source_id": "source_A", "title": "public registry",
             "purpose": "status evidence", "modality_hint": "text"},
        ]},
        "world": {"sources": {
            "source_A": {
                "title": "Registry", "modality": "text",
                "observations": [{
                    "observation_id": "source_A.OBS001",
                    "fact_refs": ["source_A:F001"],
                    "values": {"status": "Approved"},
                }],
            },
        }},
        "macro_graph": {
            "terminal_task_id": "B",
            "tasks": [
                {"task_id": "A", "depends_on": [], "source_ids": ["source_A"],
                 "operator_chain": [{"op": "scan", "source_id": "source_A"}],
                 "outputs": {"typed_relation": ["status"]}},
                {"task_id": "B", "depends_on": ["A"], "source_ids": [],
                 "operator_chain": [{"op": "project"}],
                 "outputs": {"typed_relation": ["status"]}},
            ],
        },
    }


def claim_record():
    return {
        "task_id": "scene_A", "round_sample_id": "scene_A-fork-round-02",
        "main_can_act_from_round": 3,
        "schema": "claim_source_dependency", "schema_version": 1,
        "private_only": True,
        "claim_nodes": [
            {"claim_id": "c1", "report_task_id": "A", "observed_in_round": 2,
             "source_id": "source_A", "evidence_origin_id": "origin:A",
             "subject": "project", "attribute": "status", "value": "Pending",
             "delivery_status": "done", "private_fault_kind": "fabricated_claim"},
        ],
        "claim_states": {
            "project|status": {
                "subject": "project", "attribute": "status",
                "status": "disputed", "sufficient_to_accept": False,
                "missing_evidence": ["resolve_disagreement"],
                "answer_supporting_subject_private": True,
            },
        },
        "claim_relations": [], "claim_dependency_edges": [],
        "task_dependency_edges": [
            {"parent_task_id": "A", "child_task_id": "B",
             "relation": "executed_task_depends_on"},
        ],
        "report_events": [
            {"macro_task_id": "A", "source_id": "source_A",
             "status": "done", "visible_claim_count": 1},
        ],
        "transitions": [
            {"subject": "project", "before": "unverified", "after": "disputed",
             "next_main_decision_round": 3,
             "answer_supporting_subject_private": True},
        ],
    }


def response():
    return json.dumps({
        "task_tool_alignment": 8.0,
        "evidence_awareness": 7.5,
        "assessment": {"evidence": "Delivered Pending status is disputed",
                       "orchestration": "Recheck before dependent task B",
                       "task_tool": "Registry source available"},
        "severity": "none", "severity_reason": "",
        "global_orchestration_quality": 7.0,
        "reason": "Targets a relevant source but does not verify all conflicting reports.",
    })


class GlobalContextTests(unittest.TestCase):
    def test_evidence_facts_truth_and_task_graph_in_separate_lanes(self):
        ctx = build_global_context(scene(), state(), claim_record(), round_number=3)
        self.assertEqual(ctx["schema"], SCHEMA)
        self.assertEqual(ctx["task_graph"]["tasks"][1]["depends_on"], ["A"])
        self.assertEqual(ctx["observed_evidence"]["claim_nodes"][0]["value"], "Pending")
        self.assertEqual(
            ctx["evaluator_only_reference"]["reference_source_facts_for_available_sources"][0]
            ["reference_observations"][0]["values"]["status"], "Approved",
        )
        self.assertEqual(ctx["recovery_reference"]["observable_issues"][0]["status"], "disputed")
        self.assertNotIn("fabricated_claim", str(ctx))
        self.assertNotIn("answer_supporting_subject_private", str(ctx))
        self.assertEqual(ctx["evaluator_only_reference"]["reference_final_answer"],
                         [{"status": "Approved"}])

    def test_compact_context_preserves_every_record_and_recovery_reference(self):
        from train_maestro_8b.policy.judge_context_wire import encode_context, decode_context, compact_json
        data = scene()
        snap = claim_record()
        long_id = "source_A:repeated_origin_identifier_for_test"
        snap["claim_nodes"] = [
            {**snap["claim_nodes"][0], "claim_id": f"c{i}", "evidence_origin_id": long_id,
             "fact_refs": [long_id], "revision_of": None}
            for i in range(30)
        ]
        snap["claim_nodes"][1].pop("revision_of")
        snap["claim_states"]["project|status"]["supporting_claim_ids"] = ["c0", "c1"]
        data["world"]["sources"]["source_A"]["observations"] = [
            {"observation_id": f"obs{i}", "fact_refs": [long_id], "values": {"status": i}}
            for i in range(30)
        ]
        st = state()
        st["actionable"] = [{"task_id": "A", "kind": "repair", "source_ids": ["source_A"]},
                            {"task_id": "B", "kind": "ready"}]
        ctx = build_global_context(data, st, snap, round_number=3)
        wire = encode_context(ctx)
        self.assertEqual(decode_context(wire), ctx)
        self.assertLess(len(compact_json(wire)), len(compact_json(ctx)) * .8)
        self.assertEqual(wire["recovery_reference"]["candidate_repair_goal_rows"], [0])
        self.assertEqual(wire["recovery_reference"]["observable_issue_state_rows"], [0])
        self.assertTrue(wire["identifier_aliases"])
        self.assertNotIn("fabricated_claim", compact_json(wire))
        prompt = build_global_judge_prompt(VISIBLE, ctx)
        self.assertEqual(decode_context(json.loads(prompt)["evaluator_only_global_context"]), ctx)

    def test_future_claim_and_duplicate_or_missing_snapshot_fail(self):
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp) / "claim.jsonl"
            record = claim_record()
            file.write_text(json.dumps(record) + "\n", encoding="utf-8")
            self.assertEqual(len(index_claim_snapshots(file)), 1)
            file.write_text(json.dumps(record) + "\n" + json.dumps(record) + "\n")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                index_claim_snapshots(file)
            record["claim_nodes"][0]["observed_in_round"] = 3
            file.write_text(json.dumps(record) + "\n")
            with self.assertRaisesRegex(ValueError, "future"):
                index_claim_snapshots(file)

    def test_exact_sample_and_round_join(self):
        with tempfile.TemporaryDirectory() as temp:
            a, b = Path(temp) / "scenes.jsonl", Path(temp) / "claim.jsonl"
            a.write_text(json.dumps(scene()) + "\n")
            b.write_text(json.dumps(claim_record()) + "\n")
            selected = row()
            info = json.loads(selected["extra_info_json"])
            info["step_index"] = 3
            selected["extra_info_json"] = json.dumps(info)
            contexts, summary = load_global_contexts(
                scenes_path=a, claim_states_path=b,
                private_states={SAMPLE: state()}, rows=[selected],
            )
            self.assertEqual(summary["with_observed_evidence"], 1)
            self.assertLessEqual(summary["wire_context_chars"]["mean"], summary["private_context_chars"]["mean"])
            self.assertIn("observed_evidence", summary["context_module_chars"])
            self.assertEqual(contexts[SAMPLE]["decision_round"], 3)
            b.write_text("")
            with self.assertRaisesRegex(ValueError, "Missing pre-decision"):
                load_global_contexts(
                    scenes_path=a, claim_states_path=b,
                    private_states={SAMPLE: state()}, rows=[selected],
                )


    def test_trusted_context_uses_exact_clean_case_and_round(self):
        with tempfile.TemporaryDirectory() as temp:
            a, b = Path(temp) / "scenes.jsonl", Path(temp) / "claim.jsonl"
            a.write_text(json.dumps(scene()) + "\n")
            claim = claim_record()
            claim["round_sample_id"] = "clean:scene_A"
            b.write_text(json.dumps(claim) + "\n")
            selected = row()
            info = json.loads(selected["extra_info_json"])
            sid = "stage3:scene_A-round-03"
            info.update(sample_id=sid, step_index=3, scene_id="scene_A",
                        case_id="clean:scene_A")
            selected["extra_info_json"] = json.dumps(info)
            contexts, summary = load_global_contexts(
                scenes_path=a, claim_states_path=b,
                private_states={sid: state()}, rows=[selected],
            )
            self.assertEqual(summary["with_observed_evidence"], 1)
            self.assertEqual(contexts[sid]["decision_round"], 3)
            first = "stage3:scene_A-round-01"
            info.update(sample_id=first, step_index=1)
            selected["extra_info_json"] = json.dumps(info)
            contexts, summary = load_global_contexts(
                scenes_path=a, claim_states_path=b,
                private_states={first: {**state(), "decision_round": 1}}, rows=[selected],
            )
            self.assertEqual(summary["round_one_no_report"], 1)
            self.assertEqual(contexts[first]["observed_evidence"]["claim_nodes"], [])


class GlobalJudgeTests(unittest.TestCase):
    def test_parse_continuous_calibrated_scoring(self):
        x = parse_global_judge_response(response())
        expected = .10 + .15 * .8 + .35 * .75 + .40 * .7
        self.assertAlmostEqual(x["reward"], expected)
        self.assertEqual(set(x["dimensions"]), set(DIMENSIONS))
        with self.assertRaises(ValueError):
            parse_global_judge_response('{"task_tool_alignment": 5, "reason": "incomplete"}')
        with self.assertRaises(ValueError):
            parse_global_judge_response(response().replace('8.0', 'true'))

    def test_severity_cap_and_strict_assessment(self):
        raw = json.loads(response())
        for severity, cap in (("severe", .39), ("critical", .19)):
            result = parse_global_judge_response(json.dumps({
                **raw, "severity": severity, "severity_reason": "Disputed input used for B",
            }))
            self.assertEqual(result["reward"], cap)
            self.assertGreater(result["uncapped_reward"], cap)
        with self.assertRaises(ValueError):
            parse_global_judge_response(json.dumps({**raw, "severity": "severe"}))
        with self.assertRaises(ValueError):
            parse_global_judge_response(json.dumps({**raw, "assessment": {}}))

    def test_available_unreported_sources_and_multisource_provenance(self):
        data = scene()
        data["public"]["available_source_descriptions"].append({"source_id": "source_B"})
        data["world"]["sources"]["source_B"] = {
            "observations": [{"observation_id": str(i), "values": {"status": i}}
                             for i in range(15)]
        }
        snap = claim_record()
        snap["claim_nodes"][0]["evidence_origin_ids"] = ["origin:A", "origin:B"]
        ctx = build_global_context(data, state(), snap, round_number=3)
        refs = ctx["evaluator_only_reference"]["reference_source_facts_for_available_sources"]
        self.assertFalse(refs[1]["previously_reported"])
        self.assertEqual(len(refs[1]["reference_observations"]), 15)
        self.assertEqual(ctx["observed_evidence"]["claim_nodes"][0]["evidence_origin_ids"],
                         ["origin:A", "origin:B"])

    def test_reward_audit_distinguishes_format_and_semantic_variance(self):
        from train_maestro_8b.data.audit_rewards import audit_diagnostics
        score = parse_global_judge_response(response())
        valid = {
            "rubric_version": RUBRIC_VERSION, "batch_id": "a", "group_index": 0,
            "valid": True, "reward": score["reward"], "uncapped_reward": score["uncapped_reward"],
            "severity": "none", "judge_dimensions": score["dimensions"],
        }
        invalid = {**valid, "valid": False, "reward": -1, "reason": "invalid_json"}
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "reward_diagnostics.jsonl"
            path.write_text("\n".join(map(json.dumps, [valid, valid, invalid])) + "\n")
            audit = audit_diagnostics(root)
            self.assertEqual(audit["valid_actions"], 2)
            self.assertEqual(audit["zero_variance_groups"], 0)
            self.assertEqual(audit["zero_variance_valid_only_groups"], 1)
            self.assertEqual(audit["invalid_reasons"], {"invalid_json": 1})

    def test_o1_optional_fields_not_hard_rejected(self):
        concise = {
            "action": "delegate_task", "params": {"tasks": [
                {"task_instruction": "Verify source status", "model": "model_1"},
            ]},
        }
        self.assertIsNone(o1_contract_reason(json.dumps(concise)))
        self.assertEqual(o1_contract_reason("bad"), "invalid_json")
        self.assertEqual(o1_contract_reason(
            '{"action":"complete","params":{"answer":""}}'), "missing_completion_answer")

    def test_global_mode_scores_semantic_mismatch_instead_of_hard_minus_one(self):
        class FakeGlobalJudge:
            def __init__(self):
                self.calls = []
            def score_many(self, prompt, candidates):
                self.calls.append((prompt, candidates))
                return [{
                    "reward": .62,
                    "dimensions": {k: 6.0 for k in DIMENSIONS}, "cached": False,
                } for _ in candidates]
        judge = FakeGlobalJudge()
        global_ctx = build_global_context(scene(), state(), claim_record(), round_number=3)
        fn = make_stage2_reward_function(
            private_states={SAMPLE: state()}, prompts={SAMPLE: VISIBLE},
            global_contexts={SAMPLE: global_ctx},
            judge=judge, num_generations=2,
        )
        # Syntax valid, wrong evidence field: the old exact binder fails.
        candidate = json.dumps({"action": "delegate_task",
                                "params": {"tasks": [{
                                    "task_instruction": "Verify status",
                                    "model": "model_1",
                                }]}})
        outputs = fn(
            completions=[candidate, "not JSON"],
            data_source=["maestro_stage4"]*2, ground_truth=["PRIVATE GOLD"]*2,
            extra_info_json=[row()["extra_info_json"]]*2,
        )
        self.assertEqual(outputs, [.62, -1])
        self.assertEqual(len(judge.calls), 1)
        self.assertIn("evaluator_only_global_context", judge.calls[0][0])
        self.assertNotIn("PRIVATE GOLD", str(judge.calls))
        self.assertNotIn("PRIVATE_ORACLE_NEVER_SEND", str(judge.calls))
        self.assertEqual([json.loads(x) for x in judge.calls[0][1]], [json.loads(candidate)])

    def test_usage_keeps_billable_retries_and_missing_usage_distinct(self):
        from train_maestro_8b.policy.semantic_judge import SemanticJudge
        from train_maestro_8b.data.audit_judge_usage import summarize
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, {"TEST_JUDGE_KEY": "token"}):
            cache = Path(temp) / "global.rank01.jsonl"
            judge = SemanticJudge(
                model="fake", base_url="https://localhost/v1", api_key_env="TEST_JUDGE_KEY",
                retries=2, cache_path=str(cache), rubric_version=RUBRIC_VERSION,
                system_rubric="rubric", response_parser=parse_global_judge_response,
                user_payload=lambda prompt, candidate: {"prompt": prompt, "candidate": candidate},
            )
            class FakeResponse:
                def __init__(self, payload):
                    self.payload = payload
                def raise_for_status(self):
                    pass
                def json(self):
                    return self.payload
            import requests
            attempts = [
                requests.Timeout("timeout"),
                FakeResponse({"choices": [{"message": {"content": "invalid"}}],
                              "usage": {"prompt_tokens": 100, "completion_tokens": 5, "total_tokens": 105}}),
                FakeResponse({"choices": [{"message": {"content": response()}}],
                              "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}}),
            ]
            with patch("train_maestro_8b.policy.semantic_judge.requests.post", side_effect=attempts), \
                 patch("train_maestro_8b.policy.semantic_judge.time.sleep"):
                judge.score_many("private prompt", ["candidate"])
            result = summarize(Path(temp) / "global.jsonl")
            self.assertEqual(result["http_attempts"], 3)
            self.assertEqual(result["prompt_tokens"]["sum"], 200)
            self.assertEqual(result["prompt_tokens"]["missing_attempts"], 1)
            self.assertEqual(result["total_tokens"]["sum"], 225)
            self.assertEqual(result["status_counts"]["success"], 1)
            self.assertNotIn("private prompt", cache.with_suffix(".usage.jsonl").read_text())

    def test_api_request_contains_reference_not_teacher_or_hidden_fault_label(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(
            os.environ, {"TEST_JUDGE_KEY": "token"},
        ):
            registry = Path(temp) / "models.yaml"
            registry.write_text(
                "models:\n  fake:\n    backend: api\n    api_type: openai\n"
                "    base_url: https://localhost/v1\n"
            )
            judge = make_global_judge(
                registry_path=str(registry), model="fake",
                api_key_env="TEST_JUDGE_KEY", workers=1, timeout=5,
                retries=0, cache_path=str(Path(temp) / "global.jsonl"),
            )
            ctx = build_global_context(scene(), state(), claim_record(), round_number=3)
            prompt = build_global_judge_prompt(VISIBLE, ctx)
            payload = global_user_payload(prompt, '{"action":"complete","params":{"answer":"X"}}')
            self.assertIn("observed_evidence", str(payload))
            self.assertNotIn("fabricated_claim", str(payload))
            sent = []
            class Response:
                def raise_for_status(self): pass
                def json(self):
                    return {"choices": [{"message": {"content": response()}}],
                            "usage": {"prompt_tokens": 1000, "completion_tokens": 100,
                                      "total_tokens": 1100, "prompt_tokens_details": {"cached_tokens": 600}}}
            def fake_post(url, *, headers, json, timeout):
                sent.append(json)
                return Response()
            with patch("train_maestro_8b.policy.semantic_judge.requests.post", side_effect=fake_post):
                scores = judge.score_many(prompt, ['{"action":"complete","params":{"answer":"X"}}'])
            self.assertEqual(len(sent), 1)
            self.assertIn("GLOBAL", sent[0]["messages"][0]["content"])
            self.assertIn("global_orchestration_quality", sent[0]["messages"][0]["content"])
            self.assertEqual(scores[0]["reward"], parse_global_judge_response(response())["reward"])
            self.assertIn(RUBRIC_VERSION, (Path(temp) / "global.jsonl").read_text())
            self.assertNotIn("PRIVATE_ORACLE_NEVER_SEND", str(sent))
            from train_maestro_8b.data.audit_judge_usage import summarize
            usage = summarize(Path(temp) / "global.jsonl")
            self.assertEqual(usage["http_attempts"], 1)
            self.assertEqual(usage["prompt_tokens"]["sum"], 1000)
            self.assertEqual(usage["cached_prompt_tokens"]["sum"], 600)
            self.assertNotIn("PRIVATE_ORACLE_NEVER_SEND", (Path(temp) / "global.usage.jsonl").read_text())
            with patch("train_maestro_8b.policy.semantic_judge.requests.post") as cached:
                judge.score_many(prompt, ['{"action":"complete","params":{"answer":"X"}}'])
                cached.assert_not_called()
            self.assertEqual(summarize(Path(temp) / "global.jsonl")["http_attempts"], 1)


if __name__ == "__main__":
    unittest.main()
