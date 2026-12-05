"""Production summary for the single-turn Untrusted workflow.

Detailed engineering counters and per-candidate diagnostic projections are
opt-in. The canonical summary keeps screening, publication, coverage and
strict replay invariants. Full fault-alignment projections are diagnostics only;
journals and evaluator inputs are never pruned.
"""
from __future__ import annotations

RETIRED_SUMMARY_FIELDS = frozenset({
    "capacity", "global_target_main_turns", "global_published_main_turn_gap",
    "unfilled_main_turn_budget", "single_turn_accepted", "published_episodes",
})

SUMMARY_FIELDS = (
    "status", "publication_status", "decision_unit", "mode",
    "selection_strategy", "candidate_strategy", "impact_partition",
    "candidate_goal_hints", "goal_hint_outcomes", "simulated_goal_partitions",
    "published_goal_partitions", "input_scenes", "trusted_prefixes_compiled",
    "trusted_prefixes_rejected", "trusted_prefix_rejection_reasons",
    "scenes_without_accepted_base", "rounds_extracted_from_base",
    "candidate_trials", "completed_branches", "single_turn_actionable",
    "single_turn_deduplicated", "candidate_screening_outcomes",
    "candidates_selected_for_language_review", "candidate_language_backfill_attempts",
    "contrast_catalog", "execution_coverage", "main_training_turns",
    "available_scenarios", "selected_scenarios", "published_scenario_types",
    "published_scenario_families", "published_by_perturbation", "published_by_fault_kind",
    "published_action_types",
    "published_single_turn_evidence_relations",
    "published_single_turn_coordination_patterns",
    "published_single_turn_parallelism", "published_single_turn_trusted_prior_history",
    "publication_language_review_rejected", "publication_main_action_failed",
    "subagent_report_generation_modes", "subagent_report_review_statuses",
    "main_action_generation_modes", "main_action_review_statuses",
    "decision_reward_states", "decision_reward_missing",
    "decision_reward_replay_failures", "decision_reward_unscorable",
    "claim_state_supervision_rounds", "claim_state_status_distribution",
    "publication_generation_process_leaks",
)


def production_summary(summary: dict) -> dict:
    """One concise summary; missing optional metrics are not reported as zero."""
    return {key: summary[key] for key in SUMMARY_FIELDS if key in summary}
