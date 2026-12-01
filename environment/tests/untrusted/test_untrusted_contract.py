"""Targeted tests for versioned Untrusted contracts."""
import unittest
from environment.evidence_intervention.runtime.evidence_planning import evidence_handoff_context, _IDENT
from environment.evidence_intervention.orchestration.reasoning_fidelity import reasoning_evidence_issues, reasoning_action_issues
from environment.identifiers import unknown_public_identifiers


class UntrustedContractTests(unittest.TestCase):
    def test_conditional_completion_is_not_current_completion(self):
        requests = [{"operation": "verify_conflicting_evidence"}]
        self.assertEqual(reasoning_evidence_issues(
            "Once this conflict is resolved, we can complete the task.", requests), [])
        self.assertIn("premature_completion_without_required_verification",
            reasoning_evidence_issues("We can now complete the task.", requests))
        self.assertIn("premature_completion_without_required_verification",
            reasoning_evidence_issues(
                "Once this conflict is resolved, we can complete the task. We can now complete the task.",
                requests))

    def test_full_parent_handoff_and_current_ids(self):
        key = "EVT-0123456789AB"
        reports = {"a": {"finish_result": {"result": "x " * 2500 + key, "summary": "A"}},
                   "b": {"finish_result": {"result": "PRJ-ABC", "summary": "B"}}}
        context = evidence_handoff_context({"depends_on": ["a", "b"]}, reports)
        self.assertIn(key, context)
        self.assertIn("Earlier returned group 2", context)
        self.assertEqual(_IDENT.findall(key + " ENT-ABC Dossier-X OBS-1"),
                         [key, "ENT-ABC", "Dossier-X", "OBS-1"])

    def test_route_key_typo_is_rejected_upstream(self):
        correct = "route:05012fbc5193e9e388b4"
        wrong = "route:05012fbc5193e9e88b4"
        public = correct + " ENT-974ABB091873 ENT-357E0FEE6A46"
        self.assertEqual(unknown_public_identifiers(wrong, public), [wrong])
        issues = reasoning_action_issues(
            "Reconcile " + wrong + ".", [], visible_text=public)
        self.assertTrue(any(issue.startswith("unobserved_identifier_in_reasoning:")
                            and correct in issue for issue in issues))
        self.assertEqual(reasoning_action_issues(
            "Reconcile " + correct + ".", [], visible_text=public), [])
