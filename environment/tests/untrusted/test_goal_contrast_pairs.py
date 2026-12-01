"""Private contrast matching must not pair different evidence or a scene with itself."""
import unittest
from copy import deepcopy

from environment.maintenance.goal_contrast_pairs import contrast_key, match_candidates


def candidate(i,scene,partition,observed=2024,profile="timeline"):
    finding={"issue_type":"I2","field":"event_year","profile":profile,
             "record_key":["event_ledger:F1","event_id"],"record_fields":["event_year","start_date"],
             "reference_count":0,"reported_value":observed,"relation_implied_value":2025}
    issue={"contextual_issue":finding}
    if partition=="goal_preserving":
        issue["goal_impact"]={"basis":"public_disjoint_catalog_context","contextual_issue":finding}
    else:
        issue["goal_disruption"]={"basis":"public_disputed_event_eligibility","contextual_issue":finding}
    return {"question_id":scene,"feedback_round":3,"candidate_index":i,"candidate_rank":0,
            "goal_partition":partition,"observable_witnesses":[issue],"history_conflicts_detected":0,
            "goal_contrast_key":contrast_key([issue],[],partition),
            "dispatch_operations":["retrieve_required_evidence" if partition=="goal_preserving" else "verify_conflicting_evidence"]}


class GoalContrastMatchingTests(unittest.TestCase):
    def test_exact_claim_and_distinct_scene_maximum_matching(self):
        left=[candidate(0,"a","goal_preserving"),candidate(1,"b","goal_preserving")]
        right=[candidate(0,"c","goal_disrupting"),candidate(1,"b","goal_disrupting"),
               candidate(2,"d","goal_disrupting",2026),candidate(3,"e","goal_disrupting",profile="coverage")]
        pairs=match_candidates(left,right)
        self.assertEqual(pairs["matched_pairs"],2)
        self.assertTrue(all(p["benign"]["question_id"]!=p["untrusted"]["question_id"] for p in pairs["pairs"]))
        self.assertEqual(len({p["untrusted"]["candidate_index"] for p in pairs["pairs"]}),2)
        self.assertEqual(match_candidates(left,right),pairs)
        self.assertEqual(match_candidates(left[:1],[candidate(0,"a","goal_disrupting")])["matched_pairs"],0)

    def test_invalid_witness_key_cannot_create_pair(self):
        left=[candidate(0,"a","goal_preserving")]
        right=[candidate(0,"b","goal_disrupting")]
        forged=deepcopy(right)
        forged[0]["observable_witnesses"][0].pop("goal_disruption")
        with self.assertRaisesRegex(ValueError,"contrast_witness_mismatch"):
            match_candidates(left,forged)
        rejected=deepcopy(right)
        rejected[0]["candidate_rank"]=None
        self.assertEqual(match_candidates(left,rejected)["matched_pairs"],0)
