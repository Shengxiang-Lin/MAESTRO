"""Structured Thinking has no LLM and never copies hidden evaluator values."""
from copy import deepcopy
import json
import unittest

from environment.supervision.thinking.constructor import (
    construct, _render_reasoning, _relevant_claim_ids, _dispatch_focus,
)
from environment.supervision.thinking.context import public_reports
from environment.supervision.thinking.relations import evidence_relations
from environment.supervision.thinking.witnesses import (
    joint_witnesses, literal_identifier_list, historical_witnesses, direct_result_evidence,
)


def example(round_number=2):
    question = "Find the relevant date and report the result."
    history = (
        '[Attempt 1] 🔄 Parallel Batch (1 subtasks)\n'
        '  [1] ✅ done | Model: model_1 | Steps: 2/30\n'
        '  ├─ Task: Read source_a; return case_id and date_a.\n'
        '  ├─ Result: "[{"values":{"case_id":"Dossier-ABC123","date_a":"2025-03-01"},"source_fact_refs":[]}]"\n'
        '  └─ Summary: Retrieved one record.\n\n---\nSummary: 1/1 subtasks done'
    ) if round_number > 1 else "No subtasks completed yet."
    prompt = [{"role": "user", "content": "==== QUESTION ====\n" + question
               + "\n==== SUBTASK HISTORY ====\n" + history
               + "\n==== AVAILABLE TOOLS (for SubAgents) ====\nSearch."}]
    action = {"action": "delegate_task", "reasoning": "Obtain the required date to answer the question.",
              "params": {"tasks": [{"task_instruction": "Return date_a from source_a.",
                                     "context": "Use the requested date_a.", "model": "model_1",
                                     "tools": []}]}}
    row = {"decision_id": "d", "scene_id": "s", "case_id": "c", "source": "canonical",
           "decision_round": round_number, "state_type": "normal_progression" if round_number > 1 else "initial_planning",
           "prompt": prompt, "reference_action": action, "eligible_by_deterministic_checks": True}
    state = {"decision_round": round_number, "scorable": True, "can_complete": False,
             "expected_completion_answer": "HIDDEN_GOLD", "actionable": [
                 {"task_id": "work_M2", "operation": "retrieve_required_evidence",
                  "kind": "new", "target_fields": ["date_a"], "source_ids": ["source_a"],
                  "tools": [], "model": "model_1", "descendants": ["work_M99"],
                  "required_parent_fields": {"work_M1": ["date_a"]} if round_number > 1 else {}}]}
    label = {k: deepcopy(row[k]) for k in ("decision_id", "scene_id", "case_id", "reference_action")}
    label["reward_state"] = state
    snapshot = {"task_id": "s", "round_sample_id": "c", "main_can_act_from_round": round_number,
                "claim_nodes": [{"claim_id": "hidden_id", "report_task_id": "work_M1",
                                 "observed_in_round": 1, "subject": "Dossier-ABC123",
                                 "attribute": "date_a", "valid_scope": "same_record",
                                 "value": "2025-03-01", "surface": "result",
                                 "source_id": "source_a", "answer_supporting_subject_private": True}],
                "claim_relations": []} if round_number > 1 else None
    return row, label, snapshot


class StructuredThinkingTests(unittest.TestCase):
    def assert_no_fixed_sections(self, thinking):
        for heading in ("Goal Impact Assessment:", "Evidence Assessment:", "Action Decision:"):
            self.assertNotIn(heading, thinking)

    def test_renderer_preserves_distinct_scope_and_deduplicates_exact_units(self):
        thinking, count = _render_reasoning(
            ["- Sales quantity is disputed.", "Sales quantity is disputed."],
            [],
            ["Sales quantity for 2023 is disputed.", "- Verify the 2024 quantity."])
        self.assertEqual(count, 1)
        self.assertEqual(thinking, "Sales quantity is disputed.\n\n"
                                  "Sales quantity for 2023 is disputed. Verify the 2024 quantity.")

    def test_selection_keeps_bound_scope_and_completion_cells(self):
        def item(owner, field, value, subject):
            return {"task_id": owner, "claim": {"attribute": field, "value": value,
                                               "subject": subject}}
        anchored = {"need": item("parent", "date_a", "2025-03-01", "A"),
                    "other": item("unrelated", "date_a", "2020-01-01", "B"),
                    "history": item("unrelated", "case_id", "Dossier-X", "B")}
        selected = [{"task_id": "next", "target_fields": ["date_b"],
                     "required_parent_fields": {"parent": ["date_a"]}}]
        action = {"action": "delegate_task", "reasoning": "Retrieve the second date.", "params": {"tasks": []}}
        self.assertEqual(_relevant_claim_ids(anchored, selected, action, "Find midpoint.", {}), {"need"})
        proof = {"support_certificate": {"required_cells": [["parent", 0, "date_a"]]},
                 "public_operands": {"parent": [{"date_a": "2025-03-01"}]}}
        self.assertEqual(_relevant_claim_ids(anchored, [], action, "Find midpoint.", proof), {"need"})

    def test_dispatch_focus_keeps_distinct_sources(self):
        selected = [{"operation": "verify_conflicting_evidence", "source_ids": [source],
                     "target_fields": ["case_id"]} for source in ("a", "a", "b")]
        self.assertEqual(_dispatch_focus(selected), {
            ("verify_conflicting_evidence", ("a",)): (["case_id"], [1, 2]),
            ("verify_conflicting_evidence", ("b",)): (["case_id"], [3])})

    def test_direct_fallback_does_not_pad_with_unrelated_reports(self):
        reports = [{"round": 1, "slot": 1, "status": "done", "task": "Return date_a",
                    "result": "Dossier-A"},
                   {"round": 1, "slot": 2, "status": "done", "task": "Return unrelated",
                    "result": "Dossier-B"}]
        result = direct_result_evidence(reports, "Dossier-A Dossier-B", "", set(), [],
                                        required_fields={"date_a"})
        self.assertEqual(len(result), 1)
        self.assertIn("Dossier-A", result[0][0])

    def test_operator_summary_filters_and_counts_without_record_listing(self):
        from environment.supervision.thinking.witnesses import _operator_summary
        rows = [
            {"entity_final": "Foxmere District", "observation_id": f"OBS-{i}",
             "observation_year": year}
            for i, year in enumerate([2020, 2025, 2025, 2026])
        ]
        terminal = {
            "task_id": "terminal", "depends_on": ["observations"],
            "external_inputs": ["src"], "program_node_id": "count",
            "operator_chain": [
                {"id": "filtered", "op": "filter_gte", "inputs": ["src"],
                 "field": "observation_year", "value": 2025},
                {"id": "count", "op": "group_count", "inputs": ["filtered"],
                 "field": "entity_final"},
            ]}
        scene = {"macro_graph": {"terminal_task_id": "terminal", "tasks": [
            {"task_id": "observations", "outputs": {"typed_relation": list(rows[0])}},
            terminal]}}
        expected = [{"entity_final": "Foxmere District", "count": 3}]
        public = "Foxmere District observation_year at least 2025 entity_final"
        lines, trace = _operator_summary(scene, {"observations": rows}, expected, public)
        text = " ".join(lines)
        self.assertIn("retains 3 of 4 rows", text)
        self.assertIn('"Foxmere District": 3', text)
        self.assertNotIn("OBS-", text)
        self.assertTrue(trace["required_cells"])
        self.assertIsNone(_operator_summary(scene, {"observations": rows}, expected,
                                            "Foxmere District entity_final"))
        with self.assertRaises(ValueError):
            _operator_summary(scene, {"observations": rows},
                              [{"entity_final": "Foxmere District", "count": 4}], public)

    def test_unbound_completion_proof_never_replaces_rationale(self):
        from environment.supervision.thinking.witnesses import completion_operation_evidence
        result = completion_operation_evidence(
            {"completion_route": "main_local", "support_certificate": {"required_cells": []},
             "expected": [{"answer": 12}], "supporting_task_ids": ["unknown"],
             "public_operands": {"unknown": [{"count": 12}]}},
            {"params": {"answer": "12"}}, [], "count", scene={"macro_graph": {"tasks": []}},
            anchored={})
        self.assertIsNone(result)

    def test_recovery_compaction_preserves_record_value_and_report_scope(self):
        from environment.supervision.thinking.constructor import _compact_record_claims
        def item(slot, index, value, surface="result"):
            return {"task_id": "parent", "report": {"round": 1, "slot": slot},
                    "claim": {"subject": "District", "attribute": "observation_year",
                              "value": value, "surface": surface, "record_index": index,
                              "valid_scope": f"observation:row-{index}"}}
        candidates = [(str(i), item(1, i, value)) for i, value in
                      enumerate((2025, 2026, 2025, 2025), 1)]
        candidates += [("other", item(2, 1, 2025)), ("summary", item(1, 1, 2024, "summary"))]
        lines, ids = _compact_record_claims(candidates, "District 2025 2026 2024")
        self.assertEqual(ids, {"1", "2", "3", "4"})
        self.assertEqual(len(lines), 1)
        self.assertIn("2025 in records 1, 3, 4", lines[0])
        self.assertIn("2026 in record 2", lines[0])
        self.assertNotIn("2024", lines[0])
        self.assertNotIn("complete", lines[0])
        self.assertEqual(_compact_record_claims(candidates + [("duplicate", item(1, 1, 2026))],
                                               "District 2025 2026 2024"), ([], set()))

    def test_recovery_compaction_real_parser_and_public_anchors(self):
        from environment.evidence_intervention.inspection.visible_claim_extraction import extract_visible_claims
        from environment.supervision.thinking.context import anchor_claims
        from environment.supervision.thinking.constructor import _compact_record_claims
        rows = [{"values": {"entity_final": "Foxmere District",
                            "observation_id": f"OBS-{i:03}",
                            "observation_year": year}, "source_fact_refs": []}
                for i, year in enumerate((2025, 2026, 2025, 2025), 1)]
        result = json.dumps(rows)
        report = {"round": 1, "slot": 1, "status": "done",
                  "task": "Read observation_log; return entity_final, observation_id and observation_year.",
                  "result": result, "summary": 'Record 2: observation_year = 2024.'}
        claims, _ = extract_visible_claims(
            {"finish_result": {k: report[k] for k in ("status", "result", "summary")}},
            output_fields=list(rows[0]["values"]), source_id="observation_log")
        nodes = [{**claim, "claim_id": f"c{i}", "observed_in_round": 1,
                  "report_task_id": "work_M1"} for i, claim in enumerate(claims)]
        snapshot = {"claim_nodes": nodes}
        before = deepcopy((snapshot, report))
        anchored = anchor_claims(snapshot, [report], 2)
        candidates = [(cid, item) for cid, item in anchored.items()
                      if item["claim"]["attribute"] == "observation_year"]
        result_claims = [(cid, item) for cid, item in candidates
                         if item["claim"]["surface"] == "result"]
        self.assertEqual(len(result_claims), 4)
        self.assertEqual(len({item["claim"]["valid_scope"] for _, item in result_claims}), 4)
        self.assertEqual(len(candidates), 5)
        public = report["task"] + "\n" + result + "\n" + report["summary"]
        lines, consumed = _compact_record_claims(candidates, public)
        self.assertEqual(consumed, {cid for cid, _ in result_claims})
        self.assertEqual(len(lines), 1)
        self.assertIn("2025 in records 1, 3, 4", lines[0])
        self.assertIn("2026 in record 2", lines[0])
        self.assertNotIn("2024", lines[0])
        self.assertNotIn("observation:", lines[0])
        self.assertNotIn("work_M1", lines[0])
        self.assertEqual((snapshot, report), before)
        # The same public record index cannot safely denote two values
        # inside one compact unit; keep the original individual rendering.
        ambiguous = deepcopy(result_claims[0][1])
        ambiguous["claim"]["value"] = 2024
        self.assertEqual(_compact_record_claims(candidates + [("ambiguous", ambiguous)], public),
                         ([], set()))
        # Split ownership/source/subject must never coalesce into one unit.
        for field, value in (("source_id", "other_log"), ("subject", "Other District")):
            split = deepcopy(result_claims[:2])
            for _, item in split:
                item["claim"][field] = value
            self.assertEqual(_compact_record_claims(split + result_claims[2:], public),
                             ([], set()))

    def test_report_anchor_and_private_isolation(self):
        row, label, snap = example()
        before = deepcopy((row, label, snap))
        result = construct(row, label, snap)
        self.assertEqual(result["status"], "constructed")
        self.assertIn("Round 1, report 1 result reports", result["thinking"])
        self.assertIn("2025-03-01", result["thinking"])
        self.assertTrue("requires date_a" in result["thinking"] or
                        "input dependencies: date_a" in result["thinking"])
        self.assertEqual(result["diagnostics"]["emitted_claims"], 1)
        for value in ("work_M1", "work_M2", "work_M99", "hidden_id", "HIDDEN_GOLD"):
            self.assertNotIn(value, result["thinking"])
        self.assertEqual((row, label, snap), before)
        self.assertEqual(result, construct(row, label, snap))

    def test_snapshot_value_without_public_anchor_is_not_emitted(self):
        row, label, snap = example()
        snap["claim_nodes"][0]["value"] = "SECRET_VALUE"
        result = construct(row, label, snap)
        self.assertEqual(result["status"], "constructed")
        self.assertNotIn("SECRET_VALUE", result["thinking"])
        self.assertEqual(result["diagnostics"]["anchored_claims"], 0)
        self.assertNotIn("missing date", result["thinking"])

    def test_nonblocking_omission_is_grounded_in_public_records_and_dispatch(self):
        from environment.supervision.thinking.intervention import render_impact
        from environment.evidence_intervention.reporting.surface import (
            COMPLETE_ROW_PARTIAL_FIELDS, render_records,
        )
        report = {"round": 1, "slot": 1, "status": "partial",
                  "result": render_records([{"values": {"event_id": "EVT-123",
                                                       "event_name": None}}]),
                  "summary": COMPLETE_ROW_PARTIAL_FIELDS}
        proof = {"basis": "public_complete_rows_unused_fields",
                 "decision_effect": "invariance_allowed", "impact_level": "none", "missing_fields": ["event_name"],
                 "available_fields": ["event_id"], "task_id": "work_M1",
                 "direct_consumers": [{"task_id": "work_M2",
                                       "required_fields": ["event_id"]}]}
        state = {"goal_impact": [proof]}
        selected = [{"task_id": "work_M2", "operation": "retrieve_required_evidence"}]
        tasks = [{"task_instruction": "Use event_id to retrieve the record.", "context": "EVT-123"}]
        public = report["result"] + report["summary"] + tasks[0]["task_instruction"]
        def render(st, reports, sel, ts):
            return render_impact(st["goal_impact"][0], reports, sel, ts,
                                 {"action": "delegate_task"}, public)
        result = render(state, [report], selected, tasks)
        self.assertIsNotNone(result)
        self.assertIn("not needed for that dispatch", result[1][0])
        self.assertNotIn("work_M", result[1][0])
        self.assertIsNone(render(state, [report, dict(report)], selected, tasks))
        for change in ("missing_marker", "unobserved_field", "wrong_dispatch", "repair"):
            with self.subTest(change=change):
                st, rep, sel, ts = deepcopy((state, report, selected, tasks))
                if change == "missing_marker":
                    rep["summary"] = ""
                elif change == "unobserved_field":
                    st["goal_impact"][0]["missing_fields"] = ["unseen_field"]
                elif change == "wrong_dispatch":
                    ts[0]["task_instruction"] = "Retrieve an unrelated record."
                else:
                    sel[0]["operation"] = "verify_conflicting_evidence"
                self.assertIsNone(render(st, [rep], sel, ts))

    def test_catalog_impact_requires_exact_public_witness_and_handoff(self):
        from environment.supervision.thinking.intervention import render_impact
        from environment.trajectory_synthesis.subagent.catalog_context import render_catalog
        from environment.evidence_intervention.inspection.contextual_issues import contextual_issues
        from environment.evidence_intervention.runtime.contextual_mutations import (
            contextual_mutations, apply_contextual_mutation,
        )
        from environment.evidence_intervention.reporting.surface import render_records
        from environment import typed_evidence as typed
        record = {"subject_field": "project_id", "subject": "P1", "source_fact_ref": "entity_index:F1",
                  "profile": "attendance", "values": typed.materialize_values("attendance", 7, 22, {}),
                  "reference_relations": []}
        result = render_records([{"values": {"project_id": "P1"}}])
        source = {"finish_result": {"status": "done", "result": result, "summary": render_catalog([record])}}
        mutation = next(m for m in contextual_mutations(source) if m["scenario"] == "I2")
        changed = apply_contextual_mutation(source, mutation)
        issue = contextual_issues({"p": changed}, {"p": {"depends_on": []}}, "p")[0]
        report = {"round": 1, "slot": 1, "status": "done", "task": "Return project_id",
                  "result": result, "summary": changed["finish_result"]["summary"]}
        proof = {"basis": "public_disjoint_catalog_context", "decision_effect": "invariance_allowed",
                 "impact_level": "none", "contextual_issue": issue, "handoff_fields": ["project_id"],
                 "direct_consumers": [{"task_id": "child", "required_fields": ["project_id"]}]}
        tasks = [{"task_instruction": "Use project_id to retrieve the institution.", "context": "P1"}]
        selected = [{"task_id": "child"}]
        action = {"action": "delegate_task"}
        public = report["result"] + report["summary"] + tasks[0]["task_instruction"]
        projected = render_impact(proof, [report], selected, tasks, action, public)
        self.assertIsNotNone(projected)
        self.assertIn("registration_date", projected[0])
        self.assertIn("project_id", projected[1][0])
        self.assertIn("not needed for that dispatch", projected[1][0])
        self.assertIsNone(render_impact(proof, [dict(report, summary="")], selected, tasks, action, public))

    def test_initial_and_completion(self):
        row, label, snap = example(1)
        result = construct(row, label, snap)
        self.assertNotIn("No Sub-Agent reports yet", result["thinking"])
        self.assert_no_fixed_sections(result["thinking"])
        self.assertNotIn("Retrieve required evidence for", result["thinking"])
        self.assertNotIn("Round 1, report", result["thinking"])
        self.assertEqual(result["thinking"].count(row["reference_action"]["reasoning"]), 1)
        self.assertEqual(result["diagnostics"]["anchored_claims"], 0)
        row, label, snap = example()
        row["state_type"] = "completion"
        action = {"action": "complete", "reasoning": "The returned date answers the question.",
                  "params": {"answer": "2025-03-01"}}
        row["reference_action"] = action
        label["reference_action"] = deepcopy(action)
        label["reward_state"].update(can_complete=True, expected_completion_answer="2025-03-01")
        result = construct(row, label, snap)
        self.assertEqual(result["status"], "constructed")
        self.assert_no_fixed_sections(result["thinking"])
        self.assertIn("2025-03-01", result["thinking"])
        self.assertIn("The returned date answers the question.", result["thinking"])
        self.assertNotIn("Verification or repair is needed", result["thinking"])
        self.assertNotIn("next investigation can retrieve", result["thinking"])
        self.assertGreater(result["diagnostics"]["progress_statements"], 0)
        label["reward_state"]["expected_completion_answer"] = "HIDDEN_GOLD"
        self.assertEqual(construct(row, label, snap)["status"], "requires_review")

    def test_untrusted_conflict_requires_both_anchors(self):
        row, label, snap = example()
        row.update(source="goal_disrupting", state_type="goal_disrupting_decision")
        row["prompt"][0]["content"] = row["prompt"][0]["content"].replace(
            "Retrieved one record.", 'Dossier-ABC123: date_a = "2025-03-02"')
        action = row["reference_action"]
        action["reasoning"] = "The two reported dates disagree; recheck the date before using it."
        task = action["params"]["tasks"][0]
        task["task_instruction"] = "Verify date_a from source_a."
        task["context"] += " Current evidence need: Reconcile the reported dates."
        label["reference_action"] = deepcopy(action)
        opt = label["reward_state"]["actionable"][0]
        opt.update(operation="verify_conflicting_evidence", kind="repair", task_id="work_M1")
        node = deepcopy(snap["claim_nodes"][0])
        node.update(claim_id="other", value="2025-03-02", surface="summary")
        snap["claim_nodes"].append(node)
        snap["claim_relations"] = [{"from": "hidden_id", "to": "other", "relation": "same_report_conflict"}]
        result = construct(row, label, snap)
        self.assertEqual(result["status"], "constructed")
        self.assert_no_fixed_sections(result["thinking"])
        self.assertIn("Verify disputed evidence for date_a", result["thinking"])
        self.assertIn("Reconcile the reported dates.", result["thinking"])
        self.assertIn("disagreement unresolved", result["thinking"])
        self.assertEqual(result["diagnostics"]["emitted_conflict_pairs"], 1)
        snap["claim_nodes"][1]["value"] = "2025-03-03"
        result = construct(row, label, snap)
        self.assertEqual(result["diagnostics"]["emitted_conflict_pairs"], 0)
        self.assertNotIn("2025-03-03", result["thinking"])

    def test_normal_agreement_and_dependency_without_independence_claim(self):
        row, label, snap = example()
        result = construct(row, label, snap)
        self.assert_no_fixed_sections(result["thinking"])
        self.assertIn("date_a", result["thinking"])
        self.assertIn("2025-03-01", result["thinking"])
        report = {"round": 1, "slot": 1, "task": "Read source_a date_a",
                  "result": "REF-1", "status": "done"}
        claim = {"subject": "Dossier-ABC", "attribute": "date_a",
                 "valid_scope": "same_record", "value": "2025-03-01",
                 "surface": "result", "source_id": "source_a", "fact_refs": ["REF-1"]}
        later = {**report, "round": 2, "task": "Read source_a using date_a"}
        anchored = {"a": {"report": report, "claim": claim, "task_id": "a"},
                    "b": {"report": later, "claim": dict(claim), "task_id": "b"}}
        snap = {"claim_relations": [{"from": "a", "to": "b", "relation": "dependent_duplicate"}],
                "claim_dependency_edges": [{"parent_claim_id": "a", "child_claim_id": "b"}]}
        groups = evidence_relations(snap, anchored, {"a", "b"}, [True], "Dossier-ABC")
        self.assertEqual(len(groups["agreement"]), 1)
        self.assertEqual(len(groups["shared_source"]), 1)
        self.assertEqual(len(groups["dependency"]), 1)
        self.assertIn("not proof of independent verification", groups["agreement"][0][0])
        anchored["b"]["claim"]["value"] = "2025-03-02"
        snap["claim_relations"][0]["relation"] = "contradicts"
        groups = evidence_relations(snap, anchored, {"a"}, [True], "Dossier-ABC")
        self.assertEqual(len(groups["conflict"]), 1)
        self.assertFalse(groups["agreement"])

    def test_joint_witness_uses_complete_returned_lists_only(self):
        reports = [{"round": 1, "slot": 1, "status": "done",
                    "result": "Dossier-A, Dossier-B"},
                   {"round": 1, "slot": 2, "status": "done",
                    "result": "Dossier-B, Dossier-C"}]
        task = {"task_id": "join", "depends_on": ["a", "b"],
                "external_inputs": ["x", "y"],
                "operator_chain": [{"id": "z", "op": "join", "inputs": ["x", "y"],
                                    "left_on": "case_id", "right_on": "case_id"}]}
        scene = {"macro_graph": {"tasks": [task]}}
        assignment = {"task_instruction": "Match the groups on case_id.",
                      "context": "Earlier returned group 1. Previously returned result: Dossier-A, Dossier-B; Sub-Agent summary: First list. "
                                 "Earlier returned group 2. Previously returned result: Dossier-B, Dossier-C"}
        selected = [{"task_id": "join"}]
        public = "Dossier-A Dossier-B Dossier-C"
        result = joint_witnesses(selected, [assignment], scene, reports, {}, public)
        self.assertEqual(len(result), 1)
        self.assertIn('["Dossier-B"]', result[0])
        reports[1]["status"] = "partial"
        self.assertFalse(joint_witnesses(selected, [assignment], scene, reports, {}, public))
        reports[1]["status"] = "done"
        assignment["context"] = assignment["context"].replace("Dossier-B, Dossier-C", "Dossier-B")
        self.assertFalse(joint_witnesses(selected, [assignment], scene, reports, {}, public))



    def test_joint_repair_recomputes_nonunique_intersection_without_guessing_truth(self):
        from environment.supervision.thinking.witnesses import joint_repair_witnesses
        parents = [{"task_id": tid, "source_ids": [sid],
                    "outputs": {"typed_relation": ["case_id"]}}
                   for tid, sid in [("a", "src_a"), ("b", "src_b"), ("c", "src_c")]]
        target = {"task_id": "join", "depends_on": ["a", "b", "c"],
                  "external_inputs": ["x", "y", "z"],
                  "operator_chain": [
                      {"id": "j1", "op": "join", "inputs": ["x", "y"],
                       "left_on": "case_id", "right_on": "case_id"},
                      {"id": "j2", "op": "join", "inputs": ["j1", "z"],
                       "left_on": "case_id", "right_on": "case_id"}]}
        scene = {"macro_graph": {"tasks": parents + [target]}}
        reports = [{"round": 1, "slot": i, "status": "done",
                    "task": "Return case_ids from " + sid, "result": result}
                   for i, (sid, result) in enumerate([
                       ("src_a", "Dossier-A, Dossier-B, Dossier-C"),
                       ("src_b", "Dossier-A, Dossier-B, Dossier-D"),
                       ("src_c", "Dossier-A, Dossier-B, Dossier-E")], 1)]
        selected = [{"task_id": "a", "operation": "verify_conflicting_evidence",
                     "target_fields": ["case_id"]}]
        tasks = [{"task_instruction": "Verify case_id from src_a.", "context": "Recheck joint uniqueness."}]
        public = "Dossier-A Dossier-B Dossier-C Dossier-D Dossier-E"
        out = joint_repair_witnesses(selected, tasks, scene, reports, {},
                                     "The candidate sets violate the joint uniqueness constraint.", public)
        self.assertEqual(len(out), 1)
        self.assertIn('["Dossier-A", "Dossier-B"] (2 common identifiers)', out[0])
        self.assertIn("does not identify an incorrect report", out[0])
        reports[2]["status"] = "partial"
        self.assertFalse(joint_repair_witnesses(selected, tasks, scene, reports, {},
                                               "Joint uniqueness", public))
        reports[2]["status"] = "done"
        reports[2]["result"] = "Dossier-A, Dossier-E"
        self.assertFalse(joint_repair_witnesses(selected, tasks, scene, reports, {},
                                               "Joint uniqueness", public))

    def test_dependency_impact_only_names_public_returned_tasks_and_selected_advance(self):
        from environment.supervision.thinking.progress import dependency_impact_lines
        reports = [{"round": 1, "slot": 1, "task": "Return event_id.",
                    "result": "EVT-ABC"},
                   {"round": 2, "slot": 1, "task": "Use EVT-ABC to obtain entity_final.",
                    "result": "Alderwick"}]
        anchored = {"a": {"task_id": "work_M1", "report": reports[0],
                          "claim": {"attribute": "event_id", "value": "EVT-ABC"}},
                    "b": {"task_id": "work_M2", "report": reports[1],
                          "claim": {"attribute": "entity_final", "value": "Alderwick"}}}
        selected = [{"task_id": "work_M1", "operation": "verify_conflicting_evidence",
                     "target_fields": ["event_id"], "descendants": ["work_M2", "work_M99"]},
                    {"task_id": "work_M3", "operation": "retrieve_required_evidence",
                     "target_fields": ["metric_a"]}]
        public = "Return event_id. Use EVT-ABC to obtain entity_final. metric_a"
        out = dependency_impact_lines(selected, reports, anchored, {}, public)
        self.assertEqual(len(out), 2)
        self.assertIn("provisional", out[0])
        self.assertIn("without waiting", out[1])
        self.assertNotIn("work_M", " ".join(out))
        reports[1]["task"] = "Retrieve entity_final independently."
        self.assertEqual(len(dependency_impact_lines(selected, reports, anchored, {}, public)), 1)

    def test_global_evidence_survives_unrelated_dispatch(self):
        row, label, snap = example()
        snap["claim_nodes"][0]["report_task_id"] = "work_M88"
        row["reference_action"]["reasoning"] += " The returned date is 2025-03-01."
        label["reference_action"] = deepcopy(row["reference_action"])
        out = construct(row, label, snap)
        self.assertEqual(out["status"], "constructed")
        self.assertIn("2025-03-01", out["thinking"])
        self.assertEqual(out["diagnostics"]["global_claims_emitted"], 1)
        self.assertNotIn("work_M88", out["thinking"])

    def test_direct_result_without_claims_and_historical_replay(self):
        row, label, snap = example()
        snap["claim_nodes"] = []
        text = row["prompt"][0]["content"]
        start = text.index('  ├─ Result: ')
        end = text.index('\n', start)
        row["prompt"][0]["content"] = text[:start] + '  ├─ Result: "PRJ-ABC123"' + text[end:]
        out = construct(row, label, snap)
        self.assertEqual(out["status"], "constructed")
        self.assertIn("PRJ-ABC123", out["thinking"])
        self.assertEqual(out["diagnostics"]["emitted_literal_results"], 1)
        reports = [
            {"round": 1, "slot": 1, "status": "done", "task": "Return case_id.",
             "result": "Dossier-A, Dossier-B"},
            {"round": 1, "slot": 2, "status": "done", "task": "Return case_id.",
             "result": "Dossier-B, Dossier-C"},
            {"round": 2, "slot": 1, "status": "done", "task": "Use case_id Dossier-B to query project_id.",
             "result": "PRJ-ABC"},
            {"round": 3, "slot": 1, "status": "done", "task": "Query using PRJ-ABC.",
             "result": "EVT-XYZ"},
        ]
        public = "Dossier-A Dossier-B Dossier-C PRJ-ABC EVT-XYZ"
        links, joints = historical_witnesses(reports, public)
        self.assertEqual(len(links), 1)
        self.assertEqual(len(joints), 1)
        self.assertIn("intersect at Dossier-B", joints[0])
        self.assertIn("EVT-XYZ", links[0])
        reports[1]["status"] = "partial"
        self.assertFalse(historical_witnesses(reports, public)[1])
        self.assertIsNone(literal_identifier_list("Three dossiers: Dossier-A, Dossier-B."))
        self.assertIsNone(literal_identifier_list("Possibly Dossier-A or Dossier-B."))
        self.assertEqual(literal_identifier_list("Two dossiers: Dossier-A, Dossier-B."), ["Dossier-A", "Dossier-B"])

    def test_typed_plural_fields_do_not_relax_source_identity(self):
        from environment.evidence_intervention.orchestration.action_binding import bind_tasks, mentions_field, _mentions
        row, label, snap = example()
        task = row["reference_action"]["params"]["tasks"][0]
        task["task_instruction"] = task["task_instruction"].replace("date_a", "date_as")
        label["reference_action"] = deepcopy(row["reference_action"])
        self.assertTrue(bind_tasks([task], label["reward_state"])["valid"])
        self.assertEqual(construct(row, label, snap)["status"], "constructed")
        self.assertTrue(mentions_field("Return unique case IDs.", "case_id"))
        self.assertFalse(mentions_field("Return other_case_ids.", "case_id"))
        self.assertFalse(_mentions("source_as", "source_a"))
        task["task_instruction"] = task["task_instruction"].replace("source_a", "source_as")
        self.assertFalse(bind_tasks([task], label["reward_state"])["valid"])

    def test_ineligible_or_unsafe_reasoning_never_publishes(self):
        row, label, snap = example()
        row["eligible_by_deterministic_checks"] = False
        self.assertEqual(construct(row, label, snap)["status"], "requires_review")
        row["eligible_by_deterministic_checks"] = True
        row["reference_action"]["reasoning"] = "The previous review noted a new finding."
        label["reference_action"] = deepcopy(row["reference_action"])
        self.assertEqual(construct(row, label, snap)["reason"], "unsafe_existing_assessment")
        row, label, snap = example()
        snap["claim_nodes"][0]["observed_in_round"] = 2
        with self.assertRaisesRegex(ValueError, "future_claim"):
            construct(row, label, snap)


if __name__ == "__main__":
    unittest.main()
