"""CPU-only regression tests: GLOBAL per-Action Judge, factual provenance and strict t-1."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from train_maestro.policy.global_judge import (
    DIMENSIONS, RUBRIC_VERSION, build_global_judge_prompt,
    global_user_payload, make_global_judge, parse_global_judge_response,
)
from train_maestro.policy.global_judge_context import (
    SCHEMA, build_global_context, index_claim_snapshots, load_global_contexts,
)
from train_maestro.policy.trl_reward_adapter import (
    make_stage2_reward_function, o1_contract_reason,
)
from train_maestro.tests.test_stage2_trl_reward import SAMPLE, VISIBLE, row, state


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
        "schema": "claim_source_dependency",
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
    def test_explicit_graph_and_repair_scope_are_witness_bound(self):
        data = scene()
        st = state()
        st["actionable"][0].update(kind="repair", operation="verify_conflicting_evidence",
            target_fields=["status"], repair_scope={"field_scopes":[
                {"field":"status","direct_acquisition_candidates":[{"source_id":"source_A",
                  "operator":"scan","tools":["GoogleSearchAction"],"private_truth":"SECRET"}],
                 "scope_policy":"retain_full_executable_macro"},
                {"field":"hidden_only","direct_acquisition_candidates":[]}],
                "direct_consumers":[{"task_id":"B","potentially_affected_fields":["status"]}]})
        snap = claim_record()
        snap["claim_nodes"][0]["valid_scope"] = "same_record"
        snap["claim_nodes"].append({**snap["claim_nodes"][0], "claim_id":"c2",
                                   "report_task_id":"B","value":"Denied"})
        snap["claim_states"]["project|status"].update(
            valid_scope="same_record", supporting_claim_ids=["c1","c2"])
        snap["claim_relations"] = [{"from":"c1","to":"c2","relation":"contradicts"}]
        snap["claim_dependency_edges"] = [{"parent_claim_id":"c1","child_claim_id":"c2",
                                            "relation":"same_subject_task_dependency"}]
        snap["task_dependency_edges"][0]["parent_report_observed"] = True
        snap["transitions"][0]["claim_key"] = "project|status"
        ctx = build_global_context(data,st,snap,round_number=3)
        graph = ctx["historical_assessment"]["evidence_relations"]
        self.assertEqual(len(graph["claim_relations"]),1)
        self.assertEqual(len(graph["claim_dependencies"]),1)
        self.assertEqual(len(graph["task_dependencies"]),1)
        self.assertEqual(len(graph["state_changes"]),1)
        scope = ctx["remaining_work"]["goals"][0]["repair_reference"]
        self.assertEqual(scope["observable_fields_to_review"][0]["field"],"status")
        self.assertEqual(len(scope["observable_fields_to_review"]),1)
        self.assertNotIn("SECRET",str(ctx))
        self.assertNotIn("hidden_only",str(ctx))
        self.assertNotIn("answer_supporting_subject_private",str(ctx))
        snap["claim_relations"][0]["to"] = "future"
        with self.assertRaisesRegex(ValueError,"active distinct"):
            build_global_context(data,st,snap,round_number=3)

    def test_reference_separates_history_remaining_work_and_completion_truth(self):
        data = scene()
        st = state()
        st["actionable"][0].update(kind="repair", operation="verify_conflicting_evidence",
                                   target_fields=["status"])
        st["blocked_task_ids"] = ["B"]
        ctx = build_global_context(data, st, claim_record(), round_number=3)
        self.assertEqual(ctx["schema"], SCHEMA)
        self.assertEqual(set(ctx), {"schema", "decision_round", "historical_assessment",
                                   "remaining_work", "reference_final_answer"})
        goals = {x["task"]: x for x in ctx["remaining_work"]["goals"]}
        self.assertEqual(goals["A"]["status"], "ready")
        self.assertEqual(goals["B"]["status"], "blocked")
        self.assertEqual(goals["B"]["requires"], {"A": ["status"]})
        self.assertEqual(goals["B"]["unmet_prerequisites"], ["A"])
        issues = ctx["historical_assessment"]["observable_issues"]
        self.assertEqual(issues, [])
        concern = ctx["historical_assessment"]["unlocalized_concerns"][0]
        self.assertEqual(concern["tasks"], ["A"])
        self.assertEqual(concern["affected_goals"], ["B"])
        self.assertEqual(concern["reports"][0]["value"], "Pending")
        self.assertNotIn("operator_chain", str(ctx))
        self.assertNotIn("reference_observations", str(ctx))
        self.assertNotIn("fabricated_claim", str(ctx))
        self.assertNotIn("answer_supporting_subject_private", str(ctx))
        self.assertNotIn("priority", str(ctx))
        prompt = build_global_judge_prompt(VISIBLE, ctx)
        delegate = global_user_payload(prompt, '{"action":"delegate_task","params":{"tasks":[]}}')
        complete = global_user_payload(prompt, '{"action":"complete","params":{"answer":"X"}}')
        self.assertNotIn("Approved", str(delegate))
        self.assertEqual(complete["evaluator_only_global_context"]["reference_final_answer"],
                         [{"status": "Approved"}])
        self.assertEqual({k: v for k, v in complete["evaluator_only_global_context"].items()
                          if k != "reference_final_answer"}, delegate["evaluator_only_global_context"])
        self.assertIn("reference_final_answer", ctx)

    def test_material_issue_not_generic_unverified_and_completed_work_not_repeated(self):
        data = scene()
        data["macro_graph"]["tasks"].append({
            "task_id": "C", "depends_on": [], "source_ids": ["source_A"],
            "operator_chain": [{"id": "c_op01", "op": "scan", "source_id": "source_A"}],
            "outputs": {"typed_relation": ["other"]},
        })
        st = state()
        st["actionable"] = []
        st["completed_task_ids"] = ["A", "C"]
        snap = claim_record()
        snap["claim_states"]["project|status"].update(
            status="unverified", missing_evidence=["clarify_provenance"])
        ctx = build_global_context(data, st, snap, round_number=3)
        history = ctx["historical_assessment"]
        self.assertEqual([x["task"] for x in history["completed_work"]], ["A", "C"])
        self.assertEqual(history["observable_issues"], [])
        self.assertEqual([x["task"] for x in ctx["remaining_work"]["goals"]], ["B"])
        self.assertNotIn("c_op01", str(ctx))

    def test_visible_filter_witness_without_world_or_gold(self):
        data = scene()
        task = data["macro_graph"]["tasks"][0]
        task["operator_chain"] = [
            {"id":"a_op01","op":"scan","source_id":"source_A"},
            {"id":"a_op02","op":"filter_eq","inputs":["a_op01"],"field":"cue","value":"shoreline"},
        ]
        st = state()
        st["actionable"][0].update(kind="repair", operation="verify_conflicting_evidence")
        snap = claim_record()
        snap["claim_states"]["project|status"].update(status="unverified")
        visible = (
            "==== QUESTION ====\nFind the shoreline dossier.\n"
            "==== SUBTASK HISTORY ====\n[Attempt 2] Parallel Batch (1 subtasks)\n"
            "  [1] done | Model: model_1 | Steps: 3/30\n"
            "  ├─ Task: Inspect source_A; filter records where cue equals 'shoreline'.\n"
            '  ├─ Result: "Dossier-A"\n'
            '  ├─ Summary: The executed filter retained a record with cue = "crossing".\n'
            "  └─ Trace summary:\n     Read source_A.\n"
            "==== AVAILABLE TOOLS (for SubAgents) ====\nGoogleSearchAction"
        )
        ctx = build_global_context(data, st, snap, round_number=3, visible_prompt=visible)
        issue = ctx["historical_assessment"]["observable_issues"][0]
        self.assertIn("crossing", issue["visible_witnesses"][0])
        self.assertEqual(issue["type"], "constraint_violation")
        self.assertEqual(issue["required_constraints"], [{"source": "source_A", "field": "cue", "comparison": "=", "value": "shoreline"}])
        self.assertEqual(issue["observed_value"], "crossing")
        self.assertEqual(issue["report_round"], 2)
        self.assertIn("source_A: cue", ctx["remaining_work"]["goals"][0]["goal"])
        data["gold_answer"] = [{"secret": "HIDDEN_FUTURE"}]
        data["world"]["sources"]["source_A"]["observations"] = [
            {"values": {"secret": "HIDDEN_WORLD"}}]
        other = build_global_context(data, st, snap, round_number=3, visible_prompt=visible)
        self.assertEqual(other["historical_assessment"], ctx["historical_assessment"])
        self.assertEqual(other["remaining_work"], ctx["remaining_work"])

    def test_typed_cross_report_issue_suppresses_generic_repair_hint(self):
        data = scene()
        snap = claim_record()
        snap["claim_nodes"].append({
            **snap["claim_nodes"][0], "claim_id": "c2", "report_task_id": "B",
            "value": "Rejected", "observed_in_round": 2,
        })
        snap["claim_states"]["project|status"]["supporting_claim_ids"] = ["c1", "c2"]
        st = state()
        st["actionable"][0].update(kind="repair", operation="verify_conflicting_evidence")
        from collections import Counter
        audit = Counter()
        ctx = build_global_context(data, st, snap, round_number=3, audit=audit)
        history = ctx["historical_assessment"]
        self.assertEqual(len(history["observable_issues"]), 1)
        self.assertEqual(history["observable_issues"][0]["type"], "cross_report_contradiction")
        self.assertEqual(history["observable_issues"][0]["affected_tasks"], ["A", "B"])
        self.assertEqual(history["unlocalized_concerns"], [])
        self.assertEqual(audit["suppressed_generic_repair_hints"], 1)
        self.assertNotIn("verify_conflicting_evidence", str(ctx))

    def test_source_free_latest_report_aligned_by_snapshot(self):
        data = scene()
        snap = claim_record()
        snap["claim_nodes"] = []
        snap["claim_states"] = {}
        snap["report_events"] = [{"macro_task_id": "B", "status": "partial"}]
        st = state()
        st["actionable"] = [{"task_id":"B", "kind":"repair", "operation":"complete_partial_evidence",
                             "target_fields":["status"]}]
        st["completed_task_ids"] = ["A"]
        visible = (
            "==== SUBTASK HISTORY ====\n[Attempt 2] ⚠️ partial | Model: model_1 | Steps: 1/30\n"
            "├─ Task: Combine previous records.\n"
            "├─ Result: (no result)\n"
            "└─ Summary: Required field is unavailable.\n"
            "==== AVAILABLE TOOLS (for SubAgents) ====\n"
        )
        ctx = build_global_context(data, st, snap, round_number=3, visible_prompt=visible)
        self.assertEqual(ctx["historical_assessment"]["observable_issues"][0]["type"], "missing_evidence")
        self.assertEqual(ctx["historical_assessment"]["observable_issues"][0]["affected_tasks"], ["B"])

    def test_aggregate_scope_and_join_chain_keep_distinct_products(self):
        from train_maestro.policy.judge_reference import _semantic_goal
        tasks = {
            "A": {"task_id":"A","program_node_id":"a","outputs":{"typed_relation":["entity_final"]}},
            "B": {"task_id":"B","program_node_id":"b","outputs":{"typed_relation":["entity_final","observation_year","observation_id"]}},
            "C": {"task_id":"C","program_node_id":"c","outputs":{"typed_relation":["entity_final","date_a"]}},
        }
        task = {"task_id":"D","depends_on":["A","B","C"],"source_ids":[],
                "outputs":{"typed_relation":["answer"]},"operator_chain":[
            {"id":"f","op":"filter_gte","inputs":["b"],"field":"observation_year","value":2025},
            {"id":"g","op":"group_count","inputs":["f"],"field":"entity_final"},
            {"id":"j1","op":"join","inputs":["a","c"],"left_on":"entity_final","right_on":"entity_final"},
            {"id":"j2","op":"join","inputs":["j1","g"],"left_on":"entity_final","right_on":"entity_final"},
        ]}
        goal = _semantic_goal(task, tasks)
        self.assertIn("Count selected rows in B per entity_final before subsequent joins", goal)
        self.assertIn("Match A, C, counts(B) on entity_final", goal)
        self.assertNotIn("Match A, C, B on", goal)
        self.assertNotIn("exactly one", goal)

    def test_compact_source_contract_omits_only_visible_metadata(self):
        from train_maestro.policy.judge_reference import remaining_work
        data = scene()
        data["world"]["sources"]["source_A"].update(
            access_policy={"mode":"keyed_lookup", "key_field":"id", "key_cardinality":"many"},
            schema=["id","status"], evidence_kind="fictional_project_and_event_facts",
            independence_note="Same-origin derived source")
        visible = "- source_A [text, keyed_lookup]: Registry"
        contract = remaining_work(data, state(), visible)["source_contracts"]["source_A"]
        self.assertNotIn("modality", contract)
        self.assertNotIn("access_mode", contract)
        self.assertNotIn("evidence_kind", contract)
        self.assertEqual(contract["key_cardinality"], "many")
        self.assertEqual(contract["independence_note"], "Same-origin derived source")
        full = remaining_work(data, state(), "Unknown template")["source_contracts"]["source_A"]
        self.assertEqual(full["modality"], "text")
        self.assertEqual(full["access_mode"], "keyed_lookup")

    def test_compact_visible_exact_template_preserves_actual_history_and_constraints(self):
        import ast
        from train_maestro.policy.judge_visible import (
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
            "models": "Available SubAgent model: model_1\nUse this model for every delegated subtask.",
            "attempt": "2", "max_attempts": "5", "remaining": "3",
            "question": question, "history": history, "tools": tools, "sub_models": "['model_1']",
            "retry_model_guidance": "",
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
        self.assertNotIn("Input $/1K", compact)
        self.assertIn("Attempt 2/5; remaining 3 attempts", compact)
        self.assertIn("Search facts.", compact)
        self.assertEqual(json.loads(compact.split("Parameters: ")[1]), schema)
        self.assertNotIn("Examples of good phased parallel decomposition", compact)
        self.assertNotIn("==== OUTPUT FORMAT ====", compact)
        full = build_global_context(scene(), state(), claim_record(), round_number=3)
        self.assertEqual(json.loads(build_global_judge_prompt(prompt, full))["main_visible_prompt"], compact)
        for modified in (prompt.replace(question, question + "\n==== SUBTASK HISTORY ===="),
                         prompt.replace("Examples of good phased parallel decomposition:", "New mandatory instruction:"),
                         prompt.replace("Remaining 3 attempts", "Remaining 4 attempts"),
                         prompt.replace("Available SubAgent model: model_1", "Available SubAgent model: model_2"),
                         prompt.replace("from other completed subtasks. Retried", "from other completed subtasks, or switching to a more capable model. Retried")):
            self.assertEqual(compact_visible_prompt(modified)[0], modified)
        self.assertEqual(compact_visible_prompt(VISIBLE)[0], VISIBLE)

        # Exercise the actual source renderer, with only its pricing helper
        # stubbed, so this CPU contract needs no live model or baseline imports.
        from train_maestro.policy.judge_visible import _RENDERER
        source = ast.parse(_RENDERER.read_bytes())
        source.body = [n for n in source.body if not (
            isinstance(n, ast.ImportFrom) and n.module == "orchestra.base_main_agent")]
        prices = "| Model | Input $/1K | Output $/1K |\\n| model_1 | $0.10000 | $0.20000 |"
        namespace = {"build_model_pricing_table": lambda *_: prices}
        exec(compile(source, str(_RENDERER), "exec"), namespace)
        builder = namespace["OmniGAIAMainAgentPrompt"]
        for aliases in (["model_1"], ["model_1", "model_2"]):
            rendered = builder.build_prompt(instruction=question, meta={}, prior_context="",
                                            attempt_index=2, max_attempts=5, sub_models=aliases,
                                            subtask_history=history)
            projection, mode = compact_visible_prompt(rendered)
            self.assertEqual(mode, "compact_o1_v1")
            self.assertIn(question, projection)
            self.assertIn(history, projection)
            if len(aliases) == 1:
                self.assertNotIn("Input $/1K", projection)
                self.assertIn(fields["models"], projection)
            else:
                self.assertIn(prices, projection)
                self.assertIn("Choose cheaper models", projection)

    def test_semantic_goal_preserves_lookup_and_computation_without_internal_ids(self):
        from train_maestro.policy.judge_reference import remaining_work
        data = scene()
        data["macro_graph"]["tasks"][1].update(
            source_ids=["source_A"], operator_chain=[
                {"id": "b_op01", "op": "lookup_by_key", "inputs": ["a_terminal"],
                 "source_id": "source_A", "input_key_field": "project_id",
                 "source_key_field": "project_id",
                 "evidence_acquisition": {"strategy": "search_then_extract", "tool_steps": [
                     {"tool": "GoogleSearchAction"}, {"tool": "ExtractUrlContentAction"}]}},
                {"id": "b_op02", "op": "filter_gte", "inputs": ["b_op01"], "field": "year", "value": 2025},
                {"id": "b_op03", "op": "goal_compute", "inputs": ["b_op02"],
                 "input_fields": ["date_a", "date_b"], "output_field": "duration_days",
                 "goal_operation": {"op": "temporal_difference"}},
            ])
        data["macro_graph"]["tasks"][0]["program_node_id"] = "a_terminal"
        st = state()
        st["actionable"] = []
        st["completed_task_ids"] = ["A"]
        result = remaining_work(data, st)["goals"][0]
        self.assertIn("using A.project_id", result["goal"])
        self.assertIn("year >= 2025", result["goal"])
        self.assertIn("GoogleSearchAction then ExtractUrlContentAction", result["goal"])
        self.assertIn("temporal_difference(date_a, date_b)", result["goal"])
        self.assertNotIn("b_op", str(result))
        self.assertNotIn("a_terminal", str(result))

    def test_future_claim_and_duplicate_or_missing_snapshot_fail(self):
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp) / "claim.jsonl"
            record = claim_record()
            file.write_text(json.dumps(record) + "\n", encoding="utf-8")
            self.assertEqual(len(index_claim_snapshots(file)), 1)
            for invalid in (dict(record, schema="wrong"), dict(record, private_only=False)):
                file.write_text(json.dumps(invalid) + "\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "private claim-state schema"):
                    index_claim_snapshots(file)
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
            self.assertGreater(summary["private_context_chars"]["mean"], 0)
            self.assertIn("historical_assessment", summary["context_module_chars"])
            self.assertIn("remaining_work", summary["context_module_chars"])
            self.assertIn("judge_visible_prompt_chars", summary)
            self.assertIn("delegate_task", summary["judge_input_chars_without_candidate"])
            self.assertIn("complete", summary["judge_input_chars_without_candidate"])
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
            claim["round_sample_id"] = "canonical:scene_A"
            b.write_text(json.dumps(claim) + "\n")
            selected = row()
            info = json.loads(selected["extra_info_json"])
            sid = "canonical:scene_A-round-03"
            info.update(sample_id=sid, step_index=3, scene_id="scene_A",
                        case_id="canonical:scene_A")
            selected["extra_info_json"] = json.dumps(info)
            contexts, summary = load_global_contexts(
                scenes_path=a, claim_states_path=b,
                private_states={sid: state()}, rows=[selected],
            )
            self.assertEqual(summary["with_observed_evidence"], 1)
            self.assertEqual(contexts[sid]["decision_round"], 3)
            first = "canonical:scene_A-round-01"
            info.update(sample_id=first, step_index=1)
            selected["extra_info_json"] = json.dumps(info)
            contexts, summary = load_global_contexts(
                scenes_path=a, claim_states_path=b,
                private_states={first: {**state(), "decision_round": 1}}, rows=[selected],
            )
            self.assertEqual(summary["round_one_no_report"], 1)
            self.assertEqual(contexts[first]["historical_assessment"]["observable_issues"], [])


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

    def test_severity_diagnostic_only_and_optional_assessment(self):
        raw = json.loads(response())
        expected = parse_global_judge_response(response())["reward"]
        for severity in ("none", "minor", "severe", "critical"):
            result = parse_global_judge_response(json.dumps({
                **raw, "severity": severity, "severity_reason": "Disputed input used for B",
            }))
            self.assertEqual(result["severity"], severity)
            self.assertEqual(result["reward"], expected)
            self.assertEqual(result["uncapped_reward"], expected)
            worse = parse_global_judge_response(json.dumps({
                **raw, "severity": severity, "severity_reason": "Disputed input used for B",
                "evidence_awareness": 2.0, "global_orchestration_quality": 2.0,
            }))
            self.assertAlmostEqual(worse["reward"], .10 + .15 * .8 + .35 * .2 + .40 * .2)
            self.assertLess(worse["reward"], result["reward"])
        partial = parse_global_judge_response(json.dumps({
            **raw, "severity": "severe", "severity_reason": "", "assessment": {"evidence": "observed"},
        }))
        self.assertEqual(partial["reward"], expected)
        self.assertEqual(partial["assessment"], {"evidence": "observed"})
        self.assertIn("missing_assessment.orchestration", partial["diagnostic_issues"])
        self.assertIn("missing_severity_reason", partial["diagnostic_issues"])
        numeric_only = parse_global_judge_response(json.dumps({k: raw[k] for k in DIMENSIONS}))
        self.assertEqual(numeric_only["reward"], expected)
        self.assertIsNone(numeric_only["severity"])
        self.assertIn("missing_reason", numeric_only["diagnostic_issues"])
        for invalid in (None, "8", True, 10.5, 7.2):
            with self.assertRaises(ValueError):
                parse_global_judge_response(json.dumps({**raw, "task_tool_alignment": invalid}))

    def test_available_source_capability_and_shared_origin_not_independent(self):
        data = scene()
        data["public"]["available_source_descriptions"].append({
            "source_id": "source_B", "modality_hint": "text", "access_mode": "keyed_lookup"})
        data["world"]["sources"]["source_B"] = {
            "access_policy": {"mode": "keyed_lookup", "key_field": "entity"},
            "schema": ["entity", "status"],
            "observations": [{"values": {"status": "SECRET_WORLD_VALUE"}}],
        }
        snap = claim_record()
        snap["claim_nodes"][0]["evidence_origin_ids"] = ["origin:A", "origin:B"]
        snap["claim_nodes"].append({
            **snap["claim_nodes"][0], "claim_id": "c2", "report_task_id": "B",
            "source_id": "source_B", "evidence_origin_id": "origin:B",
            "evidence_origin_ids": ["origin:B"],
        })
        ctx = build_global_context(data, state(), snap, round_number=3)
        source = ctx["remaining_work"]["source_contracts"]["source_B"]
        self.assertEqual(source["key_field"], "entity")
        self.assertEqual(source["fields"], ["entity", "status"])
        self.assertNotIn("SECRET_WORLD_VALUE", str(ctx))
        self.assertEqual(ctx["historical_assessment"]["shared_provenance"][0]["reports"], ["A", "B"])

    def test_reward_audit_distinguishes_format_and_semantic_variance(self):
        from train_maestro.data.audit_rewards import audit_diagnostics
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
            data_source=["maestro_goal_disrupting"]*2, ground_truth=["PRIVATE GOLD"]*2,
            extra_info_json=[row()["extra_info_json"]]*2,
        )
        self.assertEqual(outputs, [.62, -1])
        self.assertEqual(len(judge.calls), 1)
        self.assertIn("evaluator_only_global_context", judge.calls[0][0])
        self.assertNotIn("PRIVATE GOLD", str(judge.calls))
        self.assertNotIn("PRIVATE_ORACLE_NEVER_SEND", str(judge.calls))
        self.assertEqual([json.loads(x) for x in judge.calls[0][1]], [json.loads(candidate)])

    def test_usage_keeps_billable_retries_and_missing_usage_distinct(self):
        from train_maestro.policy.semantic_judge import SemanticJudge
        from train_maestro.data.audit_judge_usage import summarize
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
            with patch("train_maestro.policy.semantic_judge.requests.post", side_effect=attempts), \
                 patch("train_maestro.policy.semantic_judge.time.sleep"):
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
            self.assertIn("historical_assessment", str(payload))
            self.assertIn("reference_final_answer", str(payload))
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
            with patch("train_maestro.policy.semantic_judge.requests.post", side_effect=fake_post):
                scores = judge.score_many(prompt, ['{"action":"complete","params":{"answer":"X"}}'])
            self.assertEqual(len(sent), 1)
            self.assertIn("GLOBAL", sent[0]["messages"][0]["content"])
            self.assertIn("global_orchestration_quality", sent[0]["messages"][0]["content"])
            self.assertEqual(scores[0]["reward"], parse_global_judge_response(response())["reward"])
            self.assertIn(RUBRIC_VERSION, (Path(temp) / "global.jsonl").read_text())
            self.assertNotIn("PRIVATE_ORACLE_NEVER_SEND", str(sent))
            from train_maestro.data.audit_judge_usage import summarize
            usage = summarize(Path(temp) / "global.jsonl")
            self.assertEqual(usage["http_attempts"], 1)
            self.assertEqual(usage["prompt_tokens"]["sum"], 1000)
            self.assertEqual(usage["cached_prompt_tokens"]["sum"], 600)
            self.assertNotIn("PRIVATE_ORACLE_NEVER_SEND", (Path(temp) / "global.usage.jsonl").read_text())
            with patch("train_maestro.policy.semantic_judge.requests.post") as cached:
                judge.score_many(prompt, ['{"action":"complete","params":{"answer":"X"}}'])
                cached.assert_not_called()
            self.assertEqual(summarize(Path(temp) / "global.jsonl")["http_attempts"], 1)


if __name__ == "__main__":
    unittest.main()
