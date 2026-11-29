"""Targeted tests for versioned Untrusted contracts."""
import unittest
from environment.untrusted.runtime.evidence_planning import evidence_handoff_context, _IDENT
from environment.untrusted.orchestration.reasoning_fidelity import reasoning_evidence_issues


class UntrustedV3ContractTests(unittest.TestCase):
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
