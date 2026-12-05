import unittest
from environment.maintenance.audit_input_contract import check_prompt
from environment.maintenance.audit_lifecycle import distribution


class LifecycleAuditTests(unittest.TestCase):
    def test_goal_conditioned_transitions_and_eligibility(self):
        decisions, cases, supervision, thinking = [], [], [], []
        for source, action, eligible in (("canonical","complete",True),("goal_preserving","complete",True),
                                         ("goal_disrupting","delegate_task",False)):
            cid = source
            decisions.append({"decision_id":cid,"case_id":cid,"scene_id":"s","source":source,
                              "generation_mode":"llm_reviewed", "decision_round":2,"reference_action":{"action":action},
                              "prompt":[{"role":"user","content":"==== Progress ====\n[Attempt 2/10] Remaining 8 attempts"}]})
            cases.append({"case_id":cid,"scene_id":"s","source":source, **({"intervention":{"observable_scenario":{"scenario_id":"II1"}}} if source!="canonical" else {})})
            state = "completion" if action=="complete" else "goal_disrupting_decision"
            supervision.append({"decision_id":cid,"scene_id":"s","source":source,"state_type":state,"eligible_by_deterministic_checks":eligible})
            thinking.append({"decision_id":cid,"scene_id":"s","source":source,"state_type":state,"status":"constructed"})
        result = distribution(decisions,cases,supervision,thinking,{"max_attempts":10})
        self.assertEqual(result["published"]["goal_conditioned_scenarios"]["II1"]["goal_disrupting"]["transitions"], {"complete->delegate_task":1})
        self.assertEqual(result["supervision_ready"]["count"],2)
        self.assertEqual(result["rejected"],{"deterministic_checks":1})
        self.assertEqual(result["supervision_readiness_by_source"]["goal_preserving"]["reviewed_thinking_eligible"], 1)
        decisions[1]["generation_mode"] = "template"
        nonreviewed = distribution(decisions,cases,supervision,thinking,{"max_attempts":10})
        self.assertEqual(nonreviewed["supervision_ready"]["count"], 1)
        self.assertEqual(nonreviewed["rejected"]["nonreviewed_action"], 1)
        decisions[1]["generation_mode"] = "llm_reviewed"
        selected = {"train":[{**decisions[1], "action": decisions[1]["reference_action"],
                               "state_type": "completion", "scenario":"II1"}]}
        joined = distribution(decisions,cases,supervision,thinking,{"max_attempts":10},selected_splits=selected)
        self.assertEqual(joined["selected_sft_splits"]["train"]["goal_conditioned_scenarios"]["II1"]["goal_preserving"]["transitions"], {"complete->complete":1})
        self.assertIn("missing_canonical_completion_anchor:goal_disrupting",result["supervision_ready"]["warnings"])
        with self.assertRaisesRegex(ValueError,"budget_mismatch"):
            check_prompt(decisions[0],{"max_attempts":16})
        with self.assertRaisesRegex(ValueError,"coverage_mismatch"):
            distribution(decisions,cases,supervision,thinking[:-1],{"max_attempts":10})
