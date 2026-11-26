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

    def test_decision_scope_preserves_browse_same_key_and_alternatives(self):
        from train_maestro_8b.policy.judge_reference_scope import project_reference_context
        from train_maestro_8b.policy.judge_context_wire import encode_context, decode_context, compact_json
        data = scene()
        def add_source(sid, access, keys):
            data["public"]["available_source_descriptions"].append({
                "source_id": sid, "title": sid, "modality_hint": "text",
                "access_mode": access["mode"],
            })
            data["world"]["sources"][sid] = {
                "title": sid, "modality": "text", "access_policy": access,
                "schema": ["entity_id", "measurement"],
                "evidence_kind": "unverified_fictional_candidate_claims",
                "observations": [
                    {"observation_id": f"{sid}.OBS{i}", "fact_refs": [f"{sid}:F{i}"],
                     "evidence_origin_id": f"origin:{sid}:{i}",
                     "values": {"entity_id": key, "measurement": i}}
                    for i, key in enumerate(keys)
                ],
            }
        keyed = {"mode": "keyed_lookup", "key_field": "entity_id", "key_cardinality": "many"}
        add_source("lookup", keyed, ["Case-001", "Case-001", "Case-002", "Case-003"])
        add_source("future", keyed, ["Future-123", "Future-456"])
        add_source("scan", {"mode": "browse"}, ["Case-001", "Case-002"])
        add_source("unresolved", keyed, ["Unknown-123", "Unknown-456"])
        add_source("cited", keyed, ["Cited-111", "Cited-111", "Cited-222"])
        add_source("bad_schema", keyed, ["1", "2"])
        add_source("wrong_key", keyed, ["Case-001", "Case-002"])
        st = state()
        st["actionable"] = [
            {"task_id": "A", "kind": "new", "source_ids": ["lookup", "unresolved"],
             "target_fields": ["measurement"], "priority": .95, "evidence_units": ["A::measurement"]},
            {"task_id": "B", "kind": "repair", "source_ids": ["wrong_key"],
             "known_identifiers": ["Missing-999"], "target_fields": ["measurement"]},
        ]
        snap = claim_record()
        snap["claim_nodes"][0]["fact_refs"] = ["cited:F1"]
        full = build_global_context(data, st, snap, round_number=3)
        original = deepcopy(full)
        visible = "The delivered entity is Case-001, not Case-0017."
        focused, audit = project_reference_context(full, data, visible)
        refs = {s["source_id"]: s for s in focused["evaluator_only_reference"]
                ["reference_source_facts_for_available_sources"]}
        self.assertEqual(set(refs), set(data["world"]["sources"]))
        self.assertEqual(refs["lookup"]["reference_scope"]["included_rows"], 2)
        self.assertEqual(refs["lookup"]["reference_scope"]["total_rows"], 4)
        self.assertEqual(refs["future"]["reference_observations"], [])
        self.assertEqual(refs["future"]["schema"], ["entity_id", "measurement"])
        self.assertEqual(refs["future"]["access_policy"], keyed)
        self.assertEqual(refs["scan"]["reference_scope"]["included_rows"], 2)
        self.assertEqual(refs["unresolved"]["reference_scope"]["included_rows"], 2)
        self.assertEqual(refs["cited"]["reference_scope"]["included_rows"], 2)
        self.assertEqual(refs["bad_schema"]["reference_scope"]["included_rows"], 2)
        self.assertEqual(refs["wrong_key"]["reference_scope"]["included_rows"], 2)
        self.assertEqual(refs["wrong_key"]["reference_scope"]["mode"], "full_unresolved_goal_key")
        self.assertEqual(refs["lookup"]["evidence_kind"], "unverified_fictional_candidate_claims")
        self.assertEqual(audit["reference_rows_total"],
                         audit["reference_rows_retained"] + audit["reference_rows_omitted"])
        self.assertEqual(focused["observed_evidence"], full["observed_evidence"])
        self.assertEqual(focused["task_graph"], full["task_graph"])
        self.assertEqual(full, original)
        self.assertNotIn("priority", focused["scheduling_reference"]["currently_feasible_goals"][0])
        self.assertNotIn("evidence_units", focused["scheduling_reference"]["currently_feasible_goals"][0])
        self.assertEqual(focused["evaluator_only_reference"]["reference_final_answer"], data["gold_answer"])
        self.assertEqual(decode_context(encode_context(focused)), focused)
        # Selection cannot be steered by a different hidden target or answer.
        data["gold_answer"] = [{"entity_id": "Future-123"}]
        data["problem_spec"] = {"target_case": "Future-123"}
        changed = build_global_context(data, st, snap, round_number=3)
        new, audit2 = project_reference_context(changed, data, visible)
        self.assertEqual(audit, audit2)
        self.assertEqual(new["evaluator_only_reference"]["reference_source_facts_for_available_sources"],
                         focused["evaluator_only_reference"]["reference_source_facts_for_available_sources"])

    def test_value_columns_pack_uniform_rows_without_losing_values(self):
        from train_maestro_8b.policy.judge_reference_scope import _pack_values
        rows = [{"observation_id": str(i), "values": {
            "very_long_field_name": "alpha", "other_long_field_name": i,
        }} for i in range(20)]
        record = {"reference_observations": rows}
        packed = _pack_values(record)
        self.assertEqual(packed["value_columns"], ["other_long_field_name", "very_long_field_name"])
        self.assertEqual([dict(zip(packed["value_columns"], r["values"]))
                          for r in packed["reference_observations"]],
                         [r["values"] for r in rows])

    def test_compact_visible_exact_template_preserves_actual_history_and_constraints(self):
        import ast
        from train_maestro_8b.policy.judge_visible import (
            _NAMES, _template_parts, compact_visible_prompt,
        )
        parts = _template_parts()
        self.assertIsNotNone(parts, "frozen renderer must match current repo")
        question = "Which record is correct?\nUser-provided image description: blue sign."
        history = ('[Attempt 1] Parallel Batch\nTask: verify registry\n'
                   'Result: "Approved"\nSummary: "Pending"\n'
                   'Trace summary:\n  Retrieved before revision; source A.')
        schema = {"type": "object", "properties": {"query": {
            "type": "string", "description": "Required upstream key",
            "enum": ["A", "B"]}}, "required": ["query"]}
        tools = "Tool Name: GoogleSearchAction\nDescription: Search facts.\nParameters: " + json.dumps(schema, indent=2)
        fields = {
            "task_type": "Task Type: Multi-source investigation",
            "category": "Category: general",
            "modal_inputs": "Multimodal Inputs:\n  - Type: text, ID: A, Path: workspace://A",
            "models": "| Model | Input $/1K | Output $/1K |\n| model_1 | $0.10000 | $0.20000 |",
            "attempt": "2", "max_attempts": "5", "remaining": "3",
            "question": question, "history": history, "tools": tools, "sub_models": "['model_1']",
        }
        names = iter(_NAMES)
        prompt = "".join(p.value if isinstance(p, ast.Constant) else fields[next(names)]
                         for p in parts).strip()
        compact, mode = compact_visible_prompt(prompt)
        self.assertEqual(mode, "compact_o1_v1")
        self.assertLess(len(compact), len(prompt))
        self.assertIn(question, compact)
        self.assertIn(history, compact)
        self.assertIn(fields["modal_inputs"], compact)
        self.assertIn(fields["models"], compact)
        self.assertIn("Attempt 2/5; remaining 3 attempts", compact)
        self.assertIn("Search facts.", compact)
        self.assertEqual(json.loads(compact.split("Parameters: ")[1]), schema)
        self.assertNotIn("Examples of good phased parallel decomposition", compact)
        self.assertNotIn("==== OUTPUT FORMAT ====", compact)
        full = build_global_context(scene(), state(), claim_record(), round_number=3)
        self.assertEqual(json.loads(build_global_judge_prompt(prompt, full))["main_visible_prompt"], compact)
        for modified in (prompt.replace(question, question + "\n==== SUBTASK HISTORY ===="),
                         prompt.replace("Examples of good phased parallel decomposition:", "New mandatory instruction:"),
                         prompt.replace("Remaining 3 attempts", "Remaining 4 attempts")):
            self.assertEqual(compact_visible_prompt(modified)[0], modified)
        self.assertEqual(compact_visible_prompt(VISIBLE)[0], VISIBLE)

    def test_semantic_graph_preserves_operator_wiring_and_tool_order(self):
        from train_maestro_8b.policy.judge_graph import compact_task_graph
        chain = [{
            "id": "m1_op1", "op": "lookup_by_key", "inputs": ["parent_op"],
            "source_id": "A", "input_key_field": "entity", "source_key_field": "key",
            "evidence_acquisition": {
                "version": "maestro.evidence_acquisition.o1.v2",
                "execution_mode": "simulated_no_tool_execution",
                "source_id": "A", "operator": "lookup_by_key",
                "upstream_key_field": "entity", "source_key_field": "key",
                "strategy": "search_then_extract",
                "tool": "ExtractUrlContentAction", "input_binding": "discover.selected_result.url",
                "tool_steps": [
                    {"step_id": "discover", "tool": "GoogleSearchAction", "depends_on": [],
                     "input_binding": "upstream_key_query", "output": "search_result"},
                    {"step_id": "extract", "tool": "ExtractUrlContentAction",
                     "depends_on": ["discover"], "input_binding": "discover.selected_result.url",
                     "output": "page_facts"},
                ],
            },
        }, {"id": "m1_op2", "op": "filter_eq", "inputs": ["m1_op1"],
            "field": "status", "value": "approved"},
           {"id": "m1_op3", "op": "project", "inputs": ["m1_op2"], "fields": ["key"]}]
        graph = {"tasks": [{"task_id": "M1", "depends_on": ["P"], "source_ids": ["A"],
                            "outputs": {"typed_relation": ["key"]}, "operator_chain": chain}],
                 "terminal_task_id": "M1"}
        before = deepcopy(graph)
        compact = compact_task_graph(graph)
        self.assertEqual(graph, before)
        task = compact["tasks"][0]
        self.assertEqual(task["depends_on"], ["P"])
        actual = task["operator_chain"]
        if isinstance(actual, dict):
            omitted = {tuple(x) for x in actual.get("omitted", [])}
            actual = [{k: v for j, (k, v) in enumerate(zip(actual["columns"], row))
                       if (i, j) not in omitted} for i, row in enumerate(actual["rows"])]
        self.assertEqual(actual[1:], chain[1:])
        self.assertEqual(actual[0]["id"], chain[0]["id"])
        self.assertEqual(actual[0]["inputs"], chain[0]["inputs"])
        acq = actual[0]["evidence_acquisition"]
        self.assertEqual(acq["tool_steps"], chain[0]["evidence_acquisition"]["tool_steps"])
        self.assertEqual(acq["strategy"], "search_then_extract")
        self.assertNotIn("version", acq)
        self.assertNotIn("execution_mode", acq)

    def test_reference_ids_only_omit_exact_reconstructible_duplicates(self):
        from train_maestro_8b.policy.judge_graph import compact_reference_ids
        source = {
            "source_id": "source_A",
            "reference_observations": [
                {"observation_id": f"source_A.OBS{i:03d}", "fact_refs": [f"source_A:F{i:03d}"],
                 "values": {"status": i}, "evidence_origin_id": f"origin:{i}"}
                for i in range(1, 20)
            ],
        }
        original = {"evaluator_only_reference": {"reference_source_facts_for_available_sources": [source]}}
        focused = compact_reference_ids(original)
        packed = focused["evaluator_only_reference"]["reference_source_facts_for_available_sources"][0]
        self.assertIn("observation_id_rule", packed)
        for row, prior in zip(packed["reference_observations"], source["reference_observations"]):
            self.assertEqual(row["fact_refs"], prior["fact_refs"])
            self.assertEqual(row["values"], prior["values"])
            self.assertEqual(row["evidence_origin_id"], prior["evidence_origin_id"])
            self.assertEqual(row["fact_refs"][0].replace(":F", ".OBS"), prior["observation_id"])
            self.assertNotIn("observation_id", row)
        source["reference_observations"][0]["observation_id"] = "unrelated"
        self.assertEqual(compact_reference_ids(original), original)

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
            self.assertGreater(summary["wire_context_chars"]["mean"], 0)
            self.assertIn("observed_evidence", summary["context_module_chars"])
            self.assertIn("v3_wire_context_chars", summary)
            self.assertIn("reference_scope_counts", summary)
            self.assertIn("v4_wire_context_chars", summary)
            self.assertIn("judge_visible_prompt_chars", summary)
            self.assertIn("judge_input_chars_without_candidate", summary)
            self.assertLess(summary["system_rubric_chars"]["v5"], summary["system_rubric_chars"]["v4"])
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
