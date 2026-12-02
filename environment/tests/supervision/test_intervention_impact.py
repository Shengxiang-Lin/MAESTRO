"""Uniform impact representation never fills a missing public witness."""
from copy import deepcopy
import unittest

from environment.supervision.intervention_thinking import render_impact
from environment.evidence_intervention.reporting.surface import render_records, COMPLETE_ROW_PARTIAL_FIELDS
from environment.evidence_intervention.inspection.joint_evidence import public_projection_witness
from environment.tests.evidence_intervention.test_joint_evidence import task


def report(slot, fields, summary="", instruction="", status="done", round_number=1):
    return {"slot": slot, "round": round_number, "status": status,
            "task": instruction, "summary": summary,
            "result": render_records([{"values": fields}])}


def proof(basis, **fields):
    return {"basis": basis, "decision_effect": "invariance_allowed", "impact_level": "none",
            "direct_consumers": [{"task_id": "child", "required_fields": ["project_id"]}], **fields}


def render(p, reports, **kwargs):
    assignment = {"task_instruction": "Use project_id to retrieve the institution.", "context": "PRJ-A"}
    return render_impact(p, reports, [{"task_id": "child", "operation": "retrieve_required_evidence"}],
                         [assignment], {"action": "delegate_task"},
                         "\n".join(r["result"] + "\n" + r["summary"] + "\n" + r["task"] for r in reports)
                         + "\n" + assignment["task_instruction"], **kwargs)


class UniformImpactTests(unittest.TestCase):
    def test_omission_and_display_conflict(self):
        r = report(1, {"project_id": "PRJ-A", "description": None},
                   COMPLETE_ROW_PARTIAL_FIELDS, status="partial")
        p = proof("public_complete_rows_unused_fields", missing_fields=["description"], available_fields=["project_id"])
        result = render(p, [r])
        self.assertIsNotNone(result)
        self.assertIn("description", result[0])
        self.assertIn("project_id", result[1][0])
        self.assertIsNone(render(p, [dict(r, summary="")]))
        c = report(1, {"project_id": "PRJ-A", "description": "Concert"},
                   'description = "Exhibition".')
        p = proof("public_unused_display_claim_conflict", disputed_field="description")
        result = render(p, [c])
        self.assertIsNotNone(result)
        self.assertIn("description", result[0])
        self.assertIn("not needed", result[1][0])
        self.assertIsNone(render(p, [dict(c, summary='description = "Concert".')]))

    def test_cross_report_scope_and_value_guard(self):
        a = report(1, {"project_id": "PRJ-A", "description": "Concert"})
        b = report(2, {"project_id": "PRJ-A", "description": "Exhibition"}, round_number=2)
        claim = {"subject": "PRJ-A", "attribute": "description", "valid_scope": "same_record"}
        endpoint = lambda t: {"task_id": t, "direct_consumers": [{"task_id": "child", "required_fields": ["project_id"]}]}
        p = proof("public_unused_cross_report_claim_conflict", claim=claim, observed_values=["Concert", "Exhibition"],
                  endpoints=[endpoint("p"), endpoint("q")])
        anchored = {"a": {"task_id": "p", "report": a, "claim": {**claim, "value": "Concert"}},
                    "b": {"task_id": "q", "report": b, "claim": {**claim, "value": "Exhibition"}}}
        result = render(p, [a,b], anchored=anchored)
        self.assertIsNotNone(result)
        self.assertEqual(len(result[2]), 2)
        bad = deepcopy(p); bad["observed_values"][1] = "unseen"
        self.assertIsNone(render(bad, [a,b], anchored=anchored))
        self.assertIsNone(render(p, [a,b], anchored={"a": anchored["a"]}))

    def test_projection_is_recomputed_from_received_parent_records(self):
        fields = ["project_id", "description"]
        parent = task("p", fields)
        child = task("q", fields, ["p"], [{"id": "projected", "op": "project", "inputs": ["p_node"], "fields": fields}])
        scene = {"macro_graph": {"tasks": [parent, child]}}
        a = report(1, {"project_id": "PRJ-A", "description": "Concert"})
        b = report(1, {"project_id": "PRJ-A", "description": "Exhibition"},
                   instruction="Return project id and description.", round_number=2)
        to_report = lambda r: {"finish_result": {k: r[k] for k in ("status", "result", "summary")},
                               "task_instruction": r["task"]}
        witness = public_projection_witness(child, {"p": parent, "q": child},
                                            {"p": to_report(a), "q": to_report(b)})
        self.assertIsNotNone(witness)
        p = proof("public_unchanged_consumer_projection", task_id="q", **{
            k: witness[k] for k in ("issue_type", "relation", "changed_field", "identity_fields", "parent_task_ids", "expected", "returned")})
        anchored = {"a": {"task_id": "p", "report": a}, "b": {"task_id": "q", "report": b}}
        result = render(p, [a,b], scene=scene, anchored=anchored)
        self.assertIsNotNone(result)
        self.assertIn("description", result[0])
        bad = deepcopy(p); bad["expected"][0]["description"] = "unseen"
        self.assertIsNone(render(bad, [a,b], scene=scene, anchored=anchored))
        self.assertIsNone(render(p, [a,b], scene=scene, anchored={"b": anchored["b"]}))

    def test_projection_supervision_binds_the_changed_row_not_first_row(self):
        fields = ["project_id", "description"]
        parent = task("p", fields)
        child = task("q", fields, ["p"], [{"id": "out", "op": "project", "inputs": ["p_node"], "fields": fields}])
        scene = {"macro_graph": {"tasks": [parent, child]}}
        a = report(1, {"project_id": "PRJ-A", "description": "Concert"})
        b = report(1, {"project_id": "PRJ-A", "description": "Concert"},
                   instruction="Return project id and description.", round_number=2)
        rows = [{"values": {"project_id": "PRJ-A", "description": "Concert"}},
                {"values": {"project_id": "PRJ-B", "description": "Workshop"}}]
        a["result"] = render_records(rows)
        changed = deepcopy(rows)
        changed[1]["values"]["description"] = "Exhibition"
        b["result"] = render_records(list(reversed(changed)))
        to_report = lambda r: {"finish_result": {k: r[k] for k in ("status", "result", "summary")},
                               "task_instruction": r["task"]}
        witness = public_projection_witness(child, {"p": parent, "q": child},
                                            {"p": to_report(a), "q": to_report(b)})
        self.assertIsNotNone(witness)
        p = proof("public_unchanged_consumer_projection", task_id="q", **{
            k: witness[k] for k in ("issue_type", "relation", "changed_field", "identity_fields",
                                    "parent_task_ids", "expected", "returned")})
        anchored = {"a": {"task_id": "p", "report": a}, "b": {"task_id": "q", "report": b}}
        result = render(p, [a,b], scene=scene, anchored=anchored)
        self.assertIsNotNone(result)
        self.assertIn("PRJ-B", result[0])
        self.assertIn("Exhibition", result[0])
        self.assertIn("Workshop", result[0])
        bad = deepcopy(p)
        bad["returned"][0]["description"] = "Wrong"
        self.assertIsNone(render(bad, [a,b], scene=scene, anchored=anchored))
