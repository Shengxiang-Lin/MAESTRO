"""Thinking analysis must preserve public boundaries and review isolation."""
import json
import unittest

from environment.data_export.decision_thinking import author_one, thinking_issues
from environment.data_export.thinking_context import public_claim_index

PROMPT = [{"role": "user", "content":
    "==== QUESTION ====\nFind the dossier and compare counts. Provided clue: gear.\n"
    "==== SUBTASK HISTORY ====\nNo subtasks completed yet.\n"
    "==== AVAILABLE TOOLS (for SubAgents) ====\nSearch."}]
ACTION = {"action": "delegate_task", "reasoning": "Retrieve relevant records.",
          "params": {"tasks": []}}
ROW = {"decision_id": "test", "scene_id": "scene", "source": "clean",
       "state_type": "initial_planning", "eligible_by_deterministic_checks": True,
       "prompt": PROMPT, "reference_action": ACTION, "private_gold": "SECRET"}
DRAFT = "The gear clue identifies candidates; I can collect records before selecting the target."
PASS = {"verdict": "pass", "grounded": True, "action_aligned": True, "issues": []}


class Stub:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = []

    def complete_json(self, system, user, **kwargs):
        self.calls.append((system, json.loads(user), kwargs))
        return next(self.responses)


class ThinkingTests(unittest.TestCase):
    def test_guard(self):
        for text in ("The previous review correctly noted that a clue exists.",
                     "The supplied next action addresses this requirement.",
                     "The previous attempt failed to retrieve the data.",
                     "I have found Dossier-ABC123 and should query it."):
            self.assertTrue(thinking_issues(text, ACTION, row=ROW), text)
        self.assertFalse(thinking_issues(DRAFT, ACTION, row=ROW))

    def test_invalid_critique_is_rereviewed_not_relayed(self):
        author = Stub([{"thinking": DRAFT}])
        critic = Stub([{"verdict": "reject", "grounded": False, "action_aligned": True,
                        "issues": [{"type": "unsupported_claim",
                                    "thinking_excerpt": "not in actual draft",
                                    "public_excerpt": "Provided clue: gear."}]}, PASS])
        result = author_one(ROW, author, critic)
        self.assertEqual(result["status"], "accepted")
        self.assertEqual([r["status"] for r in result["attempt_log"][0]["reviews"]], ["invalid", "pass"])
        self.assertEqual(len(author.calls), 1)
        self.assertNotIn("SECRET", json.dumps(author.calls))
        self.assertNotIn("not in actual draft", json.dumps(critic.calls[1]))

    def test_valid_reject_does_not_turn_review_into_history(self):
        reject = {"verdict": "reject", "grounded": False, "action_aligned": True,
                  "issues": [{"type": "unsupported_claim", "thinking_excerpt": "gear clue identifies candidates",
                              "public_excerpt": "Provided clue: gear."}]}
        author = Stub([{"thinking": DRAFT}, {"thinking": "Use the provided gear clue to locate candidate records before resolving the identity."}])
        critic = Stub([reject, PASS])
        result = author_one(ROW, author, critic)
        self.assertEqual(result["status"], "accepted")
        self.assertEqual(result["attempts"], 2)
        revision = author.calls[1][1]
        self.assertIn("Remove or qualify", revision["editorial_constraints_not_task_history"][0])
        self.assertNotIn("gear clue identifies candidates", json.dumps(revision))
        self.assertEqual(revision["public_prompt"], PROMPT)

    def test_no_accept_without_valid_review(self):
        author = Stub([{"thinking": DRAFT}])
        critic = Stub([{}, {}])
        result = author_one(ROW, author, critic, max_revisions=0)
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(len(result["attempt_log"][0]["reviews"]), 2)

    def test_index_public_only(self):
        index = public_claim_index(PROMPT)
        self.assertTrue(index["no_subtasks_returned"])
        self.assertEqual(index["report_count_indexed"], 0)
        prompt = [{"role": "user", "content": PROMPT[0]["content"].replace(
            "No subtasks completed yet.",
            '[Attempt 1] 🔄 Parallel Batch (1 subtasks)\n'
            '  [1] ✅ done | Model: model_1 | Steps: 2/30\n'
            '  ├─ Task: Return case_id.\n'
            '  ├─ Result: "[{"values":{"case_id":"Dossier-ABC123"},"source_fact_refs":[]}]"\n'
            '  └─ Summary: Returned a dossier.\n---\nSummary: 1/1 subtasks done')}]
        index = public_claim_index(prompt)
        self.assertEqual(index["report_count_indexed"], 1)
        self.assertFalse(index["no_subtasks_returned"])
        self.assertIn("Dossier-ABC123", json.dumps(index))


if __name__ == "__main__":
    unittest.main()
