import unittest
from copy import deepcopy

from environment.tests.question_fixtures import current_scene
from environment.task_construction.auditing.quality import validate_replay
from environment.task_construction.auditing.evidence_relations import audit_evidence_relations
from environment.task_construction.planning.evidence_plan import JOINT_CANDIDATES_RULE
from environment.trajectory_synthesis.main.prompt_renderer import o1_initial_instruction
from environment.trajectory_synthesis.subagent.realize import realize_scene


class JointCandidateProfileTests(unittest.TestCase):
    def test_current_profile_uses_three_necessary_independent_sets(self):
        for i in (0, 1, 2):
            scene = current_scene(i, relation_profile="joint_candidates")
            audit = scene["difficulty_audit"]["evidence_relation_audit"]
            self.assertTrue(audit["passed"])
            self.assertEqual(audit["joint_intersection_size"], 1)
            self.assertTrue(all(n > 1 for n in audit["pairwise_intersection_sizes"]))
            self.assertEqual(audit["single_membership_substitution_opportunities"], 3)
            self.assertIn(JOINT_CANDIDATES_RULE, o1_initial_instruction(scene))
            self.assertEqual(validate_replay(scene)["status"], "valid")
            records = realize_scene(scene)["macro_tasks"]
            self.assertEqual(sum(r.get("closed_candidate_delivery") is True for r in records), 3)
            changed = deepcopy(scene)
            changed["public"]["task_input"]["observations"].pop()
            self.assertFalse(audit_evidence_relations(changed)["passed"])

    def test_mixed_access_profile_replays(self):
        scene = current_scene(0)
        self.assertEqual(scene["problem_spec"]["macro_plan"]["relation_profile"], "mixed_access")
        self.assertNotIn("evidence_relation_audit", scene["difficulty_audit"])
        self.assertEqual(validate_replay(scene)["status"], "valid")


if __name__ == "__main__":
    unittest.main()
