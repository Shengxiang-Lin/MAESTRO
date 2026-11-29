"""Regression cases for Pilot global/local scope and reviewed recovery."""
import json
import unittest

from environment.trusted.main.action_author import (
    author_delegate_action, _critic_future_plan_objection, _prior_context,
)
from environment.trusted.main.task_contract import compile_task_contract
from environment.trusted.main.reasoning_fidelity import (
    build_round_evidence_contract, check_reasoning_fidelity,
)
from environment.trusted.main.pilot_retry import select
from environment.tests.test_stage3_task_contract import assignment


class Author:
    def __init__(self):
        self.calls = 0
    def complete_json(self, system, payload):
        self.calls += 1
        if self.calls <= 2:
            return {"reasoning": "Bad draft.", "tasks": []}
        return {"reasoning": "The visible project key enables an event lookup before later analysis."}


class Critic:
    def __init__(self, passes):
        self.passes = passes
        self.calls = []
    def complete_json(self, system, payload):
        self.calls.append(json.loads(payload))
        return {"verdict": "pass" if self.passes else "fail",
                "grounded": self.passes, "assignment_fidelity": self.passes,
                "o1_style": True, "reason": "Review", "issues": []}


class MainProseRecoveryTests(unittest.TestCase):
    def test_recovery_requires_independent_review_and_preserves_slots(self):
        item = assignment()
        for passes in (True, False):
            author, critic = Author(), Critic(passes)
            result, status = author_delegate_action(
                assignments=[item], prompt="Find the eligible event for PRJ-ABC123.",
                author=author, critic=critic, max_revisions=2,
                freeze_assignment_prose=True, reasoning_only_stage3=True,
                naturalize_assignment_prose=True, recover_compiled_prose=True)
            self.assertEqual(author.calls, 3)
            self.assertEqual(status["prose_generation_mode"], "compiled_reviewed_recovery")
            self.assertEqual(len(critic.calls), 1)
            self.assertEqual(critic.calls[0]["candidate_task_prose_only"][0]["task_instruction"],
                             item["target_instruction"])
            if passes:
                self.assertEqual(result["params"]["tasks"][0]["tools"], item["tools"])
                self.assertEqual(result["params"]["tasks"][0]["context"], item["context"])
                self.assertFalse(status["naturalized_task_prose"])
            else:
                self.assertIsNone(result)

    def test_future_scope_review_is_not_automatic_acceptance(self):
        reason = "Once the birthplace is identified, I can compare the observation counts."
        review = {"verdict": "fail", "issues": [{"field": "reasoning", "quote": reason}]}
        self.assertTrue(_critic_future_plan_objection(review, reason))
        self.assertFalse(_critic_future_plan_objection(review, "The birthplace is already known."))

    def test_multi_parent_join_uses_distinct_groups_and_visible_witness(self):
        target = {"required_tools": [], "depends_on": ["a","b","c"],
                  "external_inputs": ["x","y","z"],
                  "input_schema": {f"input_{i}": ["case_id"] for i in range(3)},
                  "source_ids": [], "outputs": {"typed_relation": ["case_id"]},
                  "operator_chain": [
                      {"id":"j", "op":"join", "inputs":["x","y"], "left_on":"case_id", "right_on":"case_id"},
                      {"id":"k", "op":"join", "inputs":["j","z"], "left_on":"case_id", "right_on":"case_id"}]}
        contract = compile_task_contract(target, {})
        self.assertIn("group 1", contract["reference_instruction"])
        self.assertIn("group 2", contract["reference_instruction"])
        self.assertIn("group 3", contract["reference_instruction"])
        delivered = {k: {"finish_result": {"status":"done", "result":v, "summary":"Candidate list"}}
                     for k,v in zip("abc", ["Dossier-A, Dossier-X", "Dossier-B, Dossier-X", "Dossier-C, Dossier-X"])}
        self.assertIn("Earlier returned group 2", _prior_context(target, delivered))
        from environment.trusted.main.task_contract import public_identifier_join
        contract["observed_identifier_join"] = public_identifier_join(target, delivered)
        item = {"target_instruction":contract["reference_instruction"], "context":"",
                "source_ids":[], "output_fields":["case_id"], "needs_upstream":True,
                "semantic_contract":contract}
        evidence = build_round_evidence_contract([item], delivered)
        self.assertEqual(evidence["public"]["observed_identifier_set_relations"][0]["shared_identifiers"], ["Dossier-X"])
        self.assertIn("reasoning_visible_intersection_mismatch", check_reasoning_fidelity("The intersection of the three sets contains 8 dossiers.", evidence))
        self.assertEqual(check_reasoning_fidelity("The intersection contains one dossier.", evidence), [])

    def test_retry_selection(self):
        scenes = [{"task_id": str(i)} for i in range(5)]
        subset, bad, controls = select(scenes, scenes[1:], [{"task_id":"0"}], 2)
        self.assertEqual(bad, ["0"])
        self.assertEqual(len(controls), 2)
        self.assertEqual(len(subset), 3)
        self.assertEqual(select(scenes, scenes[1:], [{"task_id":"0"}], 2)[2], controls)
