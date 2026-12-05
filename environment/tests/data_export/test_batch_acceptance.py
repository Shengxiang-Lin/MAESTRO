"""Production validation rejects shortfalls despite successful generator status."""
import unittest
from copy import deepcopy
from environment.maintenance.validate_batch import evaluate
from environment.data_export.cases import CASE_LAYOUT
from environment.data_export.export import DATASET_SCHEMA
from environment.data_export.pairing import PAIR_SCHEMA, PAIR_VIEW


class BatchAcceptanceTests(unittest.TestCase):
    def test_readiness_uses_actual_source_action_and_thinking_status(self):
        from environment.supervision.readiness import supervision_readiness
        decisions, thinking, supervision = [], [], []
        for index, (source, action, mode, status, eligible) in enumerate((
            ("canonical", "complete", "llm_reviewed_completion", "constructed", True),
            ("goal_preserving", "complete", "llm_reviewed_completion", "requires_review", True),
            ("goal_preserving", "delegate_task", "llm_reviewed", "constructed", True),
            ("goal_disrupting", "delegate_task", "llm_reviewed_unrecognized", "constructed", True),
            ("goal_disrupting", "delegate_task", "llm_reviewed_contract_frozen", "constructed", False),
        )):
            common = {"decision_id": str(index), "scene_id": "s", "source": source}
            decisions.append({**common, "reference_action": {"action": action}, "generation_mode": mode})
            thinking.append({**common, "status": status, **({"reason": "proof_missing"} if status == "requires_review" else {})})
            supervision.append({**common, "eligible_by_deterministic_checks": eligible})
        report = supervision_readiness(decisions, thinking, supervision)
        self.assertEqual(report["goal_preserving"]["completion_fraction"], 0.5)
        self.assertEqual(report["goal_preserving"]["reviewed_thinking_eligible"], 1)
        self.assertEqual(report["goal_preserving"]["thinking_review_reasons"], {"proof_missing": 1})
        self.assertEqual(report["goal_disrupting"]["reviewed_thinking_eligible"], 0)
        self.assertEqual(report["canonical"]["reviewed_thinking_eligible_fraction"], 1.0)
        with self.assertRaisesRegex(ValueError, "readiness_decision_coverage_mismatch"):
            supervision_readiness(decisions, thinking[:-1], supervision)

    def test_gate_distinguishes_counts_and_review_pending(self):
        q = {"requested": 50, "generated": 47,
             "quality": {"replay_pass": 47, "replay_fail": 0}}
        t = {"status": "partial", "main_accepted_scenes": 42}
        cap = {"phase": "after_review", "target": 250, "accepted": 250,
               "target_gap": 0, "structural_target_gap": 0}
        u = {"status": "done", "mode": "llm", "main_training_turns": 250,
             "published_action_types": {"delegate_task": 230, "complete": 20},
             "published_scenario_types": {"I1": 40, "I2": 38, "I3": 35,
                                           "II1": 41, "II2": 58, "II3": 38},
             **{k: 0 for k in ("decision_reward_missing", "decision_reward_unscorable",
                               "decision_reward_replay_failures", "publication_generation_process_leaks")}}
        sources = {"canonical": 345, "goal_disrupting": 250}
        m = {"schema": DATASET_SCHEMA, "case_layout": CASE_LAYOUT,
             "pair_schema": PAIR_SCHEMA, "derived_file_sha256": {PAIR_VIEW: "fixture"},
             "base_file_sha256": {"decisions.jsonl": "fixture"},
             "evidence_context": {"schema": "fixture"},
             "decision_supervision": {"schema": "fixture"},
             "scene_count": 42, "accepted_goal_disrupting_cases": 250, "paired_decisions": 250,
             "decision_sources": sources, "decision_count": 595,
             "private_context": {"missing_claim_snapshots": 0, "present_claim_snapshots": 553,
                                 "required_claim_snapshots": 553},
             "thinking_supervision": {"status_counts": {"constructed": 593, "requires_review": 2}}}
        quality = {"source_counts": sources, "exact_duplicate_decision_rows": 0,
                   "reward_state_coverage": {"missing": 0, "invalid": 0, "unscorable": 0, "valid_by_source": sources},
                   "source_action_counts": {"canonical": {"delegate_task": 303, "complete": 42},
                                            "goal_disrupting": u["published_action_types"]},
                   "action_contract_conflict_groups": 0,
                   "source_generation_modes": {
                       k: {"llm_reviewed_contract_frozen": v} for k, v in sources.items()}}
        args = (q, t, u, cap, m, quality)
        # Benign has an exact accepted-decision disrupting_target and partition.
        from environment.evidence_intervention.output_layout import production_summary
        shared_args = deepcopy(args)
        shared_args[2]["impact_partition"] = "goal_disrupting"
        shared_args[2]["published_goal_partitions"] = {"goal_disrupting": 250}
        src = {**sources, "goal_preserving": 250}
        shared_args[4].update(decision_sources=src,
                              accepted_goal_preserving_cases=250, decision_count=845)
        shared_args[4]["thinking_supervision"]["status_counts"]["constructed"] = 843
        shared_args[5]["source_counts"] = src
        shared_args[5]["reward_state_coverage"]["valid_by_source"] = src
        shared_args[5]["source_action_counts"]["goal_preserving"] = {"delegate_task": 230, "complete": 20}
        shared_args[5]["source_generation_modes"]["goal_preserving"] = {"llm_reviewed_contract_frozen": 250}
        preserving = production_summary({**shared_args[2], "impact_partition": "goal_preserving",
            "published_goal_partitions": {"goal_preserving": 250},
            "candidate_goal_hints": {"noncritical_candidate": 300},
            "goal_hint_outcomes": {"noncritical_candidate": {"goal_preserving": 250, "unclassified": 50}},
            "simulated_goal_partitions": {"goal_preserving": 250, "unclassified": 50}})
        preserving_capacity = deepcopy(cap)
        self.assertEqual(preserving["candidate_goal_hints"], {"noncritical_candidate": 300})
        self.assertIn("goal_hint_outcomes", preserving)
        self.assertEqual(preserving["published_action_types"], {"delegate_task": 230, "complete": 20})
        report = evaluate(*shared_args, questions=50, disrupting_target=250,
                          preserving=preserving, preserving_target=250, preserving_capacity=preserving_capacity)
        self.assertEqual(report["status"], "pass")
        self.assertEqual(report["requires_manual_review"], 2)
        from environment.supervision.action_contract import REVIEWED_MODES
        for source in src:
            for mode in ("llm_reviewed_unrecognized", "template"):
                wrong = deepcopy(shared_args)
                wrong[5]["source_generation_modes"][source] = {mode: src[source]}
                self.assertEqual(evaluate(*wrong, questions=50, disrupting_target=250, preserving=preserving,
                                 preserving_target=250, preserving_capacity=preserving_capacity)["status"], "fail")
            for mode in REVIEWED_MODES:
                valid = deepcopy(shared_args)
                valid[5]["source_generation_modes"][source] = {mode: src[source]}
                self.assertEqual(evaluate(*valid, questions=50, disrupting_target=250, preserving=preserving,
                                 preserving_target=250, preserving_capacity=preserving_capacity)["status"], "pass")
            incomplete = deepcopy(shared_args)
            incomplete[5]["source_generation_modes"][source] = {"llm_reviewed": src[source] - 1}
            self.assertEqual(evaluate(*incomplete, questions=50, disrupting_target=250, preserving=preserving,
                             preserving_target=250, preserving_capacity=preserving_capacity)["status"], "fail")
        for key in ("capacity", "single_turn_accepted", "published_episodes", "global_target_main_turns"):
            obsolete_summary = deepcopy(shared_args)
            obsolete_summary[2][key] = 250
            self.assertIn("retired_intervention_summary_fields", evaluate(*obsolete_summary, questions=50, disrupting_target=250,
                          preserving=preserving, preserving_target=250, preserving_capacity=preserving_capacity)["errors"])
        wrong_capacity = {**preserving_capacity, "phase": "before_review"}
        self.assertIn("goal_preserving_capacity_target_mismatch", evaluate(*shared_args, questions=50, disrupting_target=250,
                      preserving=preserving, preserving_target=250, preserving_capacity=wrong_capacity)["errors"])
        duplicate_metadata = deepcopy(shared_args)
        duplicate_metadata[4]["sample_types"] = dict(src)
        self.assertIn("retired_sample_type_summary", evaluate(*duplicate_metadata, questions=50, disrupting_target=250,
                      preserving=preserving, preserving_target=250, preserving_capacity=preserving_capacity)["errors"])
        for key in ("missing", "invalid", "unscorable"):
            broken_rewards = deepcopy(shared_args)
            broken_rewards[5]["reward_state_coverage"][key] = 1
            self.assertIn("unified_reward_coverage", evaluate(*broken_rewards, questions=50, disrupting_target=250,
                          preserving=preserving, preserving_target=250, preserving_capacity=preserving_capacity)["errors"])
        duplicate_rewards = deepcopy(shared_args)
        duplicate_rewards[4]["missing_decision_reward_states"] = 0
        self.assertIn("retired_reward_coverage_summary", evaluate(*duplicate_rewards, questions=50, disrupting_target=250,
                      preserving=preserving, preserving_target=250, preserving_capacity=preserving_capacity)["errors"])
        wrong_count = deepcopy(shared_args)
        wrong_count[4]["decision_count"] += 1
        self.assertIn("unified_decision_count", evaluate(*wrong_count, questions=50, disrupting_target=250,
                      preserving=preserving, preserving_target=250, preserving_capacity=preserving_capacity)["errors"])
        broken = deepcopy(shared_args)
        broken[2]["main_training_turns"] = 249
        broken[2]["decision_reward_missing"] = 1
        report = evaluate(*broken, questions=50, disrupting_target=250, preserving=preserving, preserving_target=250, preserving_capacity=preserving_capacity)
        self.assertEqual(report["status"], "fail")
        self.assertIn("goal_disrupting_target_not_met", report["errors"])
        self.assertIn("decision_reward_missing", report["errors"])
        with self.assertRaises(TypeError):
            evaluate(*shared_args, questions=50, disrupting_target=250)
        self.assertIn("unified_source_counts", evaluate(*args, questions=50, disrupting_target=250,
                      preserving=preserving, preserving_target=250, preserving_capacity=preserving_capacity)["errors"])
        short = {**preserving, "main_training_turns": 249, "status": "partial"}
        self.assertIn("goal_preserving_target_not_met", evaluate(*shared_args, questions=50, disrupting_target=250,
            preserving=short, preserving_target=250, preserving_capacity=preserving_capacity)["errors"])
        tampered = {**preserving, "published_goal_partitions": {"goal_disrupting": 250}}
        self.assertIn("goal_preserving_impact_partition", evaluate(*shared_args, questions=50, disrupting_target=250,
            preserving=tampered, preserving_target=250, preserving_capacity=preserving_capacity)["errors"])

        report = evaluate(*shared_args, questions=50, disrupting_target=250, preserving=preserving, preserving_target=250, preserving_capacity=preserving_capacity)
        self.assertEqual(report["action_counts_by_partition"]["canonical"]["complete"], 42)
        self.assertEqual(report["action_counts_by_partition"]["goal_preserving"]["complete"], 20)
        self.assertEqual(report["scenario_counts_by_partition"]["goal_preserving"], preserving["published_scenario_types"])
        missing_family = {**preserving, "published_scenario_types": {"I1": 250}}
        self.assertIn("goal_preserving_scenario_coverage", evaluate(*shared_args, questions=50, disrupting_target=250,
            preserving=missing_family, preserving_target=250, preserving_capacity=preserving_capacity)["errors"])
        mismatched_actions = {**preserving, "published_action_types": {"delegate_task": 250}}
        self.assertIn("goal_preserving_action_coverage", evaluate(*shared_args, questions=50, disrupting_target=250,
            preserving=mismatched_actions, preserving_target=250, preserving_capacity=preserving_capacity)["errors"])
        broken_actions = deepcopy(shared_args)
        broken_actions[5]["source_action_counts"]["canonical"] = {"delegate_task": 345}
        self.assertIn("canonical_action_coverage", evaluate(*broken_actions, questions=50, disrupting_target=250,
            preserving=preserving, preserving_target=250, preserving_capacity=preserving_capacity)["errors"])

        legacy = {"accepted": 250, "target_review_attempts": 250}
        self.assertIn("goal_preserving_impact_partition", evaluate(*shared_args, questions=50, disrupting_target=250,
            preserving=legacy, preserving_target=250, preserving_capacity=preserving_capacity)["errors"])

        obsolete = deepcopy(shared_args)
        obsolete[4]["schema"] = "obsolete_dataset"
        obsolete[4].pop("evidence_context")
        obsolete[4]["derived_file_sha256"]["views/obsolete.jsonl"] = "fixture"
        report = evaluate(*obsolete, questions=50, disrupting_target=250, preserving=preserving, preserving_target=250, preserving_capacity=preserving_capacity)
        self.assertEqual(report["status"], "fail")
        self.assertIn("current_dataset_schema", report["errors"])
        self.assertIn("missing_manifest_section:evidence_context", report["errors"])
        self.assertIn("current_pair_view_layout", report["errors"])
