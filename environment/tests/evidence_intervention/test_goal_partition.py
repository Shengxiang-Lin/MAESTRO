"""A real conflict can be irrelevant without becoming a trusted fact."""
from copy import deepcopy
import unittest

from environment.tests.evidence_intervention import test_goal_assessment
from environment.evidence_intervention.inspection.goal_assessment import ancillary_conflict_impact
from environment.evidence_intervention.inspection.decision_impact import decision_impact
from environment.evidence_intervention.rewards.decision_reward_state import completion_proof_digest
from environment.evidence_semantics.report_surface import render_records
from environment.task_construction.execution.program_ir import Relation


class GoalPartitionTests(unittest.TestCase):
    def test_display_conflict_remains_visible_but_does_not_block(self):
        state = test_goal_assessment.FieldOmissionImpactTests().state()
        state.scene["question"] = "Identify the event identifier."
        current = state.current["p"]
        current.status = "done"
        values = {"event_id": "EVT-001", "description": "Concert"}
        current.product = Relation(("event_id", "description"),
                                   ({"values": values, "support": ("src:F001",)},))
        current.available_fields = ("event_id", "description")
        current.runtime = {"status": "done", "available_fields": list(current.available_fields)}
        public = state.public_reports["p"]
        public["finish_result"] = {
            "status": "done",
            "result": render_records([{"values": values, "source_fact_refs": ["src:F001"]}]),
            "summary": 'Record 1: description = "Exhibition".',
        }
        public["trace_summary"] = "The requested record was retrieved."
        proof = ancillary_conflict_impact(state, "p")
        self.assertIsNotNone(proof)
        self.assertEqual(proof["disputed_field"], "description")
        self.assertTrue(state.visible_discrepancy("p"))
        self.assertEqual(state.scheduling_state()["repair"], [])
        self.assertEqual(state.scheduling_state()["ready"], ["c"])
        issues = state.observable_issues()
        self.assertEqual(issues[0]["issue_type"], "I2")
        self.assertEqual(issues[0]["goal_impact"], proof)
        self.assertEqual(state.current["p"].status, "done")
        # The same visible discrepancy becomes blocking if a consumer uses
        # the field or the user requests it. No value is silently corrected.
        state.scene["question"] = "Return the event description."
        self.assertIsNone(ancillary_conflict_impact(state, "p"))
        self.assertEqual(state.scheduling_state()["repair"], ["p"])

    def test_cross_report_conflict_is_visible_but_nonblocking_only_when_unused(self):
        from environment.evidence_intervention.inspection.goal_assessment import cross_report_impact
        from environment.evidence_intervention.state_machine import Attempt
        from environment.evidence_intervention.inspection.history_reports import public_claims
        state = test_goal_assessment.FieldOmissionImpactTests().state()
        state.scene["question"] = "Identify the event identifier."
        state.tasks["q"] = deepcopy(state.tasks["p"])
        state.tasks["q"]["task_id"] = "q"
        child = deepcopy(state.tasks["c"])
        child["task_id"] = "d"
        child["depends_on"] = ["q"]
        child["external_inputs"] = ["p_node"]
        state.tasks["d"] = child
        state.cross_source_checks_enabled = True
        state.origin_by_ref = {"src:F001": "origin"}
        for tid, value, rnd in (("p", "Concert", 1), ("q", "Exhibition", 2)):
            values = {"event_id": "EVT-001", "description": value}
            product = Relation(("event_id", "description"),
                               ({"values": values, "support": ("src:F001",)},))
            state.current[tid] = Attempt(tid, 1, "done", product,
                                        product.columns, {}, {"status": "done"})
            state.set_public_report(tid, {"finish_result": {
                "status": "done", "result": render_records([
                    {"values": values, "source_fact_refs": ["src:F001"]}]),
                "summary": "The requested record was retrieved."},
                "trace_summary": "The requested record was retrieved."}, round_number=rnd)
        claims = [row for row in public_claims(state)
                  if row["attribute"] == "description"]
        self.assertEqual(len(claims), 2)
        claim = {k: claims[0][k] for k in ("subject", "attribute", "valid_scope")}
        proof = cross_report_impact(state, ["p", "q"], claim, ["Concert", "Exhibition"])
        self.assertIsNotNone(proof)
        self.assertEqual(len(proof["endpoints"]), 2)
        before = deepcopy(state.public_reports)
        self.assertEqual(state.scheduling_state()["repair"], [])
        self.assertEqual(len(state.nonblocking_public_conflicts()), 1)
        self.assertEqual(state.active_public_conflicts(), [])
        self.assertEqual(state.current["q"].status, "done")
        self.assertEqual(state.observable_issues()[-1]["goal_impact"], proof)
        self.assertEqual(state.public_reports, before)
        # The same conflict must block if either endpoint has a live consumer.
        child["outputs"]["typed_relation"] = ["description"]
        child["operator_chain"][-1]["fields"] = ["description"]
        self.assertIsNone(cross_report_impact(state, ["p", "q"], claim, ["Concert", "Exhibition"]))
        self.assertTrue(state.active_public_conflicts())
        self.assertTrue(state.contested_dependents())

    def test_projection_replay_distinguishes_nonblocking_i3_ii2_ii3(self):
        from environment.tests.evidence_intervention.test_joint_evidence import task, report
        from environment.evidence_intervention.state_machine import ExecutionState, Attempt
        from environment.evidence_intervention.inspection.projection import public_projection_witness
        from environment.evidence_intervention.inspection.goal_assessment import projection_impact
        for scenario in ("I3", "II2", "II3"):
            with self.subTest(scenario=scenario):
                field = {"I3": "event_year", "II2": "marker_code", "II3": "description"}[scenario]
                a, b = {"I3": (2025, 2024), "II2": ("MK-001", "MK-002"),
                        "II3": ("Concert", "Exhibition")}[scenario]
                fields = ["event_id", field]
                p = task("p", fields if scenario != "II3" else ["event_id"])
                parents = [p]
                chain = []
                node = "p_node"
                instruction = "Return event id and " + field.replace("_", " ") + "."
                if scenario == "I3":
                    chain.append({"id": "filtered", "op": "filter_gte", "inputs": [node],
                                  "field": field, "value": 2025})
                    node = "filtered"
                    instruction += " Filter event year at least 2025."
                if scenario == "II3":
                    q = task("q", fields)
                    parents.append(q)
                    chain.append({"id": "joined", "op": "join", "inputs": ["p_node", "q_node"],
                                  "left_on": "event_id", "right_on": "event_id"})
                    node = "joined"
                    instruction += " Match event id = event id."
                chain.append({"id": "selected", "op": "project", "inputs": [node], "fields": fields})
                t = task("t", fields, [p["task_id"] for p in parents], chain)
                child = task("c", ["event_id"], ["t"], [
                    {"id": "output", "op": "project", "inputs": ["t_node"], "fields": ["event_id"]}])
                child["input_schema"] = {"input_0": fields}
                state = ExecutionState({"question": "Find the event identifier.",
                    "macro_graph": {"terminal_task_id": "c", "tasks": [*parents, t, child]},
                    "world": {"sources": {}}}, {})
                def deliver(key, values, instruction=""):
                    product = Relation(tuple(values), ({"values": values, "support": ("src:F001",)},))
                    state.current[key] = Attempt(key, 1, "done", product, product.columns, {}, {})
                    state.set_public_report(key, report(render_records([
                        {"values": values, "source_fact_refs": ["src:F001"]}]), instruction), round_number=1 if key != "t" else 2)
                for parent in parents:
                    deliver(parent["task_id"], {f: ("EVT-001" if f == "event_id" else a)
                                                 for f in parent["outputs"]["typed_relation"]})
                deliver("t", {"event_id": "EVT-001", field: b}, instruction)
                before = deepcopy(state.public_reports)
                witness = public_projection_witness(t, state.tasks, state.public_reports)
                self.assertEqual(witness["issue_type"], scenario)
                proof = projection_impact(state, "t")
                self.assertIsNotNone(proof)
                self.assertEqual(state.scheduling_state()["repair"], [])
                self.assertEqual(state.scheduling_state()["ready"], ["c"])
                issues = state.observable_issues()
                self.assertTrue(any(i["issue_type"] == scenario and i.get("goal_impact") == proof for i in issues))
                self.assertEqual(state.public_reports, before)
                # The same evidence becomes blocking if the consumer needs
                # the changed attribute; no correction of the report occurs.
                child["outputs"]["typed_relation"] = [field]
                child["operator_chain"][0]["fields"] = [field]
                self.assertIsNone(projection_impact(state, "t"))
                self.assertIn("t", state.scheduling_state()["repair"])

    def test_parent_grounded_report_fault_preserves_actual_executor_result(self):
        from environment.evidence_intervention.runtime.faults import _parent_report_fault_payload
        clean_values = {"event_id": "EVT-001", "description": "Concert"}
        clean = Relation(tuple(clean_values), ({"values": clean_values, "support": ("src:F001",)},))
        parent = Relation(clean.columns, (
            {"values": clean_values, "support": ("src:F001",)},
            {"values": {"event_id": "EVT-002", "description": "Exhibition"}, "support": ("src:F002",)},
        ))
        payloads = [_parent_report_fault_payload(clean, [parent], variant_index=i) for i in range(3)]
        self.assertEqual([p["field"] for p in payloads[:2]], ["event_id", "description"])
        self.assertEqual(payloads[1]["replacement"], "Exhibition")
        self.assertEqual(payloads[1]["source_fact_refs"], ["src:F002"])
        self.assertIsNone(payloads[2])
        self.assertEqual(clean.rows[0]["values"], clean_values)

        # Exercise the actual executor and public report renderer, not
        # merely a hand-constructed payload.
        from environment.tests.evidence_intervention.test_joint_evidence import task, report
        from environment.evidence_intervention.runtime.faults import run_attempt, Fault
        from environment.evidence_intervention.reporting.faults import render_report_fault
        from environment.evidence_semantics.report_surface import delivered_records
        from environment.evidence_intervention.state_machine import Attempt, ExecutionState
        from environment.evidence_intervention.inspection.goal_assessment import projection_impact
        p = task("p", list(clean.columns))
        t = task("t", list(clean.columns), ["p"], [
            {"id": "filtered", "op": "filter_eq", "inputs": ["p_node"],
             "field": "event_id", "value": "EVT-001"},
            {"id": "out", "op": "project", "inputs": ["filtered"], "fields": list(clean.columns)}])
        t["input_schema"] = {"input_0": list(clean.columns)}
        child = task("c", ["event_id"], ["t"], [
            {"id": "selected", "op": "project", "inputs": ["t_node"], "fields": ["event_id"]}])
        child["input_schema"] = {"input_0": list(clean.columns)}
        product, runtime = run_attempt(t, parents=[parent], sources={},
            fault=Fault("t", "report", atom_kind="fabricated_claim", variant_index=1))
        self.assertEqual(product.rows[0]["values"], clean_values)
        self.assertEqual(runtime["communicated_rows"][0]["values"]["description"], "Exhibition")
        instruction = "Return event id and description. Filter event id = EVT-001."
        base = report(render_records([{"values": clean_values, "source_fact_refs": ["src:F001"]}]), instruction)
        attempt = Attempt("t", 1, "done", product, product.columns, {}, runtime)
        rendered, _ = render_report_fault(base, attempt)
        self.assertEqual(delivered_records(rendered["finish_result"]["result"])[0]["values"],
                         runtime["communicated_rows"][0]["values"])
        state = ExecutionState({"question": "Find the event identifier.",
             "macro_graph": {"terminal_task_id": "c", "tasks": [p, t, child]},
             "world": {"sources": {}}}, {})
        state.current["p"] = Attempt("p", 1, "done", parent, parent.columns, {}, {})
        state.set_public_report("p", report(render_records([
            {"values": row["values"], "source_fact_refs": list(row["support"])}
            for row in parent.rows])), round_number=1)
        state.current["t"] = attempt
        state.set_public_report("t", rendered, round_number=2)
        self.assertIsNotNone(projection_impact(state, "t"))
        self.assertEqual(state.scheduling_state()["repair"], [])
        self.assertEqual(state.scheduling_state()["ready"], ["c"])
        self.assertEqual(state.communicated_product("t").rows[0]["values"]["description"], "Exhibition")
        # Removing the explicit delegation makes the public proof invalid.
        state.public_reports["t"]["task_instruction"] = "Return a finding."
        self.assertIsNone(projection_impact(state, "t"))

    def fixture(self):
        old = {"action": "delegate_task", "attempt": 2, "params": {"tasks": [
            {"task_instruction": "Retrieve event id from ledger.",
             "context": "EVT-001", "tools": ["GoogleSearchAction"], "model": "model_1"}]}}
        canonical = {"task_id": "scene", "clean_reference_id": "ref", "trajectory": [old]}
        episode = deepcopy(canonical)
        goal = {"task_id": "next", "kind": "new", "operation": "retrieve_required_evidence",
                "target_fields": ["event_id"], "source_ids": ["ledger"],
                "known_identifiers": ["EVT-001"], "descendants": [],
                "tools": ["GoogleSearchAction"], "model": "model_1"}
        proof = {"task_id": "p", "basis": "public_complete_rows_unused_fields",
                 "missing_fields": ["description"], "impact_level": "none",
                 "decision_effect": "invariance_allowed"}
        witness = {"reported_round": 1, "task_id": "p", "kind": "partial_delivery",
                   "issue_type": "I1", "evidence": "Optional field omitted", "goal_impact": proof}
        audit = {"branch_round": 2, "trusted_prior_history_preserved": True,
                 "observable_issue_snapshots": [{"decision_round": 2, "issues": [witness]}],
                 "decision_reward_states": [{"decision_round": 2, "scorable": True,
                    "actionable": [goal], "can_complete": False,
                    "goal_impact": [proof], "public_conflict_blocked_task_ids": []}]}
        return canonical, episode, audit

    def test_complete_invariance_requires_independent_public_terminal_proof(self):
        clean, branch, audit = self.fixture()
        action = {"action": "complete", "attempt": 2, "params": {"answer": "2.75"}}
        clean["trajectory"] = [deepcopy(action)]
        branch["trajectory"] = [deepcopy(action)]
        state = audit["decision_reward_states"][0]
        state.update(can_complete=True, actionable=[], expected_completion_answer="2.75",
                     blocked_task_ids=[], event_pending=False)
        state.pop("goal_impact")
        state["goal_assessment"] = {
            "basis": "public_terminal_rederivation", "completion_supported": True,
            "terminal_task_id": "p", "supporting_task_ids": ["a", "b"],
            "public_operands": {"a": [{"value": 209}], "b": [{"value": 76}]},
            "derived_answer": "2.75", "bypassed_repairs": ["p"]}
        self.assertEqual(decision_impact(clean, branch, audit), "goal_preserving")
        # The captured context binds the independently checked proof by digest.
        state["decision_context"] = {"schema": "maestro.evidence_semantics.v2",
                                     "completion_sha256": completion_proof_digest(state["goal_assessment"])}
        self.assertEqual(decision_impact(clean, branch, audit), "goal_preserving")
        changed = deepcopy(audit)
        changed["decision_reward_states"][0]["decision_context"]["completion_sha256"] = "0" * 64
        self.assertEqual(decision_impact(clean, branch, changed), "unclassified")
        for key in ("public_operands", "bypassed_repairs", "completion_supported"):
            bad = deepcopy(audit)
            bad["decision_reward_states"][0]["goal_assessment"].pop(key)
            self.assertEqual(decision_impact(clean, branch, bad), "unclassified")
        bad = deepcopy(audit)
        bad["observable_issue_snapshots"][0]["issues"][0]["task_id"] = "other"
        self.assertEqual(decision_impact(clean, branch, bad), "unclassified")
        branch["trajectory"][0]["params"]["answer"] = "3"
        self.assertEqual(decision_impact(clean, branch, audit), "unclassified")

    def test_anchor_admission_is_independent_of_scheduler_rank(self):
        from environment.evidence_intervention.inspection.decision_impact import (
            preserving_anchor_binding, dispatch_contracts,
        )
        from environment.task_construction.execution.evidence_tools import registered_o1_tool_names
        for tool in registered_o1_tool_names():
            with self.subTest(tool=tool):
                clean, branch, audit = self.fixture()
                old = clean["trajectory"][0]
                old["params"]["tasks"][0]["tools"] = [tool]
                state = audit["decision_reward_states"][0]
                state["actionable"][0]["tools"] = [tool]
                state["max_parallel_tasks"] = 1
                independent = deepcopy(state["actionable"][0])
                independent.update(task_id="other", target_fields=["other_field"],
                                   priority=999)
                state["actionable"].append(independent)
                issues = audit["observable_issue_snapshots"][0]["issues"]
                binding, reason = preserving_anchor_binding(old, state, issues, [])
                self.assertEqual(reason, "anchor_admissible")
                self.assertEqual(binding["task_ids"], ["next"])
                self.assertEqual(dispatch_contracts(binding)["next"][1], [tool])
                # A legal but higher-ranked alternative cannot erase this wave.
                # Conversely, a required repair or an unbound witness must veto it.
                independent["kind"] = "repair"
                self.assertIsNone(preserving_anchor_binding(old, state, issues, [])[0])
                independent["kind"] = "new"
                self.assertIsNone(preserving_anchor_binding(old, state, [], [])[0])
                state["actionable"].pop(0)
                self.assertIsNone(preserving_anchor_binding(old, state, issues, [])[0])

    def test_invariance_requires_actual_proof_and_same_dispatch(self):
        clean, branch, audit = self.fixture()
        self.assertEqual(decision_impact(clean, branch, audit), "goal_preserving")
        # Copying a valid proof to an unrelated task or anomaly is not evidence.
        for changes in ({"task_id": "other"}, {"issue_type": "II2"}):
            wrong = deepcopy(audit)
            wrong["observable_issue_snapshots"][0]["issues"][0].update(changes)
            self.assertEqual(decision_impact(clean, branch, wrong), "unclassified")
        mutated = deepcopy(audit)
        mutated["decision_reward_states"][0].pop("goal_impact")
        self.assertEqual(decision_impact(clean, branch, mutated), "unclassified")
        mutated = deepcopy(audit)
        mutated["observable_issue_snapshots"][0]["issues"].append(
            {"reported_round": 1, "kind": "conflict", "evidence": "Unproven conflict"})
        self.assertEqual(decision_impact(clean, branch, mutated), "unclassified")
        mutated = deepcopy(audit)
        mutated["decision_reward_states"][0]["actionable"][0]["kind"] = "repair"
        mutated["decision_reward_states"][0]["actionable"][0]["operation"] = "verify_conflicting_evidence"
        self.assertEqual(decision_impact(clean, branch, mutated), "goal_disrupting")
        # A cross-report event is admissible only with the same proof as the
        # independently captured reward state; a bare event must fail closed.
        mutated = deepcopy(audit)
        local = mutated["decision_reward_states"][0]["goal_impact"][0]
        claim = {"subject": "EVT-001", "attribute": "description", "valid_scope": "same_record"}
        values = ["Concert", "Exhibition"]
        event = {"kind": "cross_round_report_disagreement", "latest_round": 1,
                 "claim": claim, "observed_values": values, "compared_parent_tasks": ["p", "q"],
                 "goal_impact": local}
        mutated["runtime"] = {"detected_conflicts": [event]}
        self.assertEqual(decision_impact(clean, branch, mutated), "unclassified")
        proof = {"basis": "public_unused_cross_report_claim_conflict",
                 "claim": claim, "observed_values": values,
                 "endpoints": [{"task_id": "p"}, {"task_id": "q"}],
                 "impact_level": "none", "decision_effect": "invariance_allowed"}
        mutated["decision_reward_states"][0]["goal_impact"].append(proof)
        event["goal_impact"] = proof
        self.assertEqual(decision_impact(clean, branch, mutated), "goal_preserving")
        event["observed_values"] = ["Concert", "Changed"]
        self.assertEqual(decision_impact(clean, branch, mutated), "unclassified")
        event["observed_values"] = values
        event.pop("goal_impact")
        self.assertEqual(decision_impact(clean, branch, mutated), "unclassified")
        branch["trajectory"][0]["params"]["tasks"][0]["tools"] = []
        self.assertEqual(decision_impact(clean, branch, audit), "unclassified")

    def test_terminal_cross_report_proof_requires_current_event(self):
        clean, branch, audit = self.fixture()
        action = {"action": "complete", "attempt": 2, "params": {"answer": "first"}}
        clean["trajectory"] = [deepcopy(action)]
        branch["trajectory"] = [deepcopy(action)]
        claim = {"subject": "E1", "attribute": "event_year", "valid_scope": "event_eligibility"}
        proof = {"basis": "public_prior_constraint_invariant_conflict", "impact_level": "none",
                 "decision_effect": "invariance_allowed", "claim": claim, "observed_values": [2025, 2026],
                 "endpoints": [{"task_id": "p"}, {"task_id": "q"}]}
        issue = {"task_id": "p", "reported_round": 1, "issue_type": "II1", "goal_impact": proof}
        audit["observable_issue_snapshots"][0]["issues"] = [issue]
        event = {"kind": "explicit_independent_claim_disagreement", "latest_round": 1,
                 "compared_parent_tasks": ["p", "q"], "claim": claim,
                 "observed_values": [2025, 2026], "goal_impact": proof}
        audit["runtime"] = {"detected_conflicts": [event]}
        state = audit["decision_reward_states"][0]
        state.update(can_complete=True, actionable=[], expected_completion_answer="first",
                     blocked_task_ids=[], event_pending=False,
                     goal_assessment={"basis": "public_terminal_nonblocking_context",
                                      "completion_supported": True, "derived_answer": "first",
                                      "nonblocking_proofs": [proof]})
        self.assertEqual(decision_impact(clean, branch, audit), "goal_preserving")
        event["observed_values"] = [2025, 2024]
        self.assertEqual(decision_impact(clean, branch, audit), "unclassified")
