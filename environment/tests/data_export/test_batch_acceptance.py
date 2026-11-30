"""Production validation rejects shortfalls despite successful generator status."""
import unittest
from copy import deepcopy
from environment.maintenance.validate_batch import evaluate
from environment.data_export.cases import CASE_LAYOUT
from environment.data_export.export import DATASET_SCHEMA
from environment.data_export.pairing import PAIR_SCHEMA, PAIR_VIEW


class BatchAcceptanceTests(unittest.TestCase):
    def test_gate_distinguishes_counts_and_review_pending(self):
        q = {"requested": 50, "generated": 47,
             "quality": {"replay_pass": 47, "replay_fail": 0}}
        t = {"status": "partial", "main_accepted_scenes": 42}
        cap = {"phase": "after_review", "target": 250, "accepted": 250,
               "target_gap": 0, "structural_target_gap": 0}
        u = {"status": "done", "mode": "llm", "main_training_turns": 250,
             "capacity": {k: v for k, v in cap.items() if k != "phase"},
             "published_scenario_types": {"I1": 40, "I2": 38, "I3": 35,
                                           "II1": 41, "II2": 58, "II3": 38},
             **{k: 0 for k in ("decision_reward_missing", "decision_reward_unscorable",
                               "decision_reward_replay_failures", "publication_generation_process_leaks")}}
        sources = {"clean": 345, "untrusted": 250}
        m = {"schema": DATASET_SCHEMA, "case_layout": CASE_LAYOUT,
             "pair_schema": PAIR_SCHEMA, "derived_file_sha256": {PAIR_VIEW: "fixture"},
             "base_file_sha256": {"decisions.jsonl": "fixture"},
             "evidence_context": {"schema": "fixture"},
             "decision_supervision": {"schema": "fixture"},
             "scene_count": 42, "accepted_fault_cases": 250, "paired_decisions": 250,
             "decision_sources": sources, "decision_count": 595,
             "missing_decision_reward_states": 0, "decision_reward_states_by_source": sources,
             "private_context": {"missing_claim_snapshots": 0, "present_claim_snapshots": 553,
                                 "required_claim_snapshots": 553},
             "thinking_supervision": {"status_counts": {"constructed": 593, "requires_review": 2}}}
        quality = {"source_counts": sources, "exact_duplicate_decision_rows": 0,
                   "action_contract_conflict_groups": 0,
                   "source_generation_modes": {
                       k: {"llm_reviewed_contract_frozen": v} for k, v in sources.items()}}
        args = (q, t, u, cap, m, quality)
        report = evaluate(*args, questions=50, target=250)
        self.assertEqual(report["status"], "pass")
        self.assertEqual(report["requires_manual_review"], 2)
        broken = deepcopy(args)
        broken[2]["main_training_turns"] = 249
        broken[2]["decision_reward_missing"] = 1
        report = evaluate(*broken, questions=50, target=250)
        self.assertEqual(report["status"], "fail")
        self.assertIn("untrusted_target_not_met", report["errors"])
        self.assertIn("decision_reward_missing", report["errors"])

        obsolete = deepcopy(args)
        obsolete[4]["schema"] = "obsolete_dataset"
        obsolete[4].pop("evidence_context")
        obsolete[4]["derived_file_sha256"]["views/obsolete.jsonl"] = "fixture"
        report = evaluate(*obsolete, questions=50, target=250)
        self.assertEqual(report["status"], "fail")
        self.assertIn("current_dataset_schema", report["errors"])
        self.assertIn("missing_manifest_section:evidence_context", report["errors"])
        self.assertIn("current_pair_view_layout", report["errors"])
