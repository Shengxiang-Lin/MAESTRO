"""Current source-fingerprint contract for canonical and intervention generation.

Paths are repository-relative and common dependencies have one owner. Explicit
phase-specific source sets keep generation resume invalidation intentional.
"""
from __future__ import annotations

from pathlib import Path

from environment.persistence import file_digest

ROOT = Path(__file__).resolve().parents[1]
PROMPT_RENDERER = "environment/trajectory_synthesis/main/prompt_renderer.py"


SHARED_SOURCES = (
    "environment/data_export/identity.py",
    "environment/decision_supervision.py",
    "environment/evidence_intervention/inspection/conflict_detection.py",
    "environment/evidence_intervention/inspection/contextual_issues.py",
    "environment/evidence_intervention/inspection/goal_assessment.py",
    "environment/evidence_intervention/inspection/goal_rows.py",
    "environment/evidence_intervention/inspection/goal_support.py",
    "environment/evidence_intervention/inspection/joint_evidence.py",
    "environment/evidence_intervention/inspection/observable_issues.py",
    "environment/evidence_intervention/inspection/projection.py",
    "environment/evidence_intervention/inspection/public_goal.py",
    "environment/evidence_intervention/inspection/public_records.py",
    "environment/evidence_intervention/inspection/visible_claim_extraction.py",
    "environment/evidence_intervention/reporting/context_acquisition.py",
    "environment/evidence_intervention/reporting/surface.py",
    "environment/evidence_intervention/runtime/contextual_mutations.py",
    "environment/evidence_semantics/alternatives.py",
    "environment/evidence_semantics/completion_contract.py",
    "environment/evidence_semantics/decision.py",
    "environment/evidence_semantics/diagnostics.py",
    "environment/evidence_semantics/materialized_support.py",
    "environment/evidence_semantics/policy.py",
    "environment/evidence_semantics/rationale_claims.py",
    "environment/evidence_semantics/support.py",
    "environment/evidence_semantics/support_trace.py",
    "environment/generation_manifest.py",
    "environment/persistence.py",
    "environment/schema.py",
    "environment/task_construction/execution/program_ir.py",
    "environment/trajectory_synthesis/main/action/assignment.py",
    "environment/trajectory_synthesis/main/action/completion.py",
    "environment/trajectory_synthesis/main/action/contract.py",
    "environment/trajectory_synthesis/main/action/delegation.py",
    "environment/trajectory_synthesis/main/action/prompts.py",
    "environment/trajectory_synthesis/main/action/review.py",
    "environment/trajectory_synthesis/main/action/validation.py",
    PROMPT_RENDERER,
    "environment/trajectory_synthesis/main/trajectory_builder.py",
    "environment/trajectory_synthesis/subagent/report/surface.py",
    "orchestra/base_main_agent.py",
)

CANONICAL_SOURCES = (
    "benchmark/omnigaia/tools/audio_analysis.py",
    "benchmark/omnigaia/tools/execute_code.py",
    "benchmark/omnigaia/tools/extract_url_jina.py",
    "benchmark/omnigaia/tools/google_search.py",
    "benchmark/omnigaia/tools/multimodal_toolkit.py",
    "benchmark/omnigaia/tools/video_analysis.py",
    "environment/task_construction/execution/evidence_tools.py",
    "environment/trajectory_synthesis/main/generate_turns.py",
    "environment/trajectory_synthesis/main/reasoning_fidelity.py",
    "orchestra/prompts/omnigaia.py",
)

INTERVENTION_SOURCES = (
    "environment/authoring/clients.py",
    "environment/evidence_intervention/canonical_prefix.py",
    "environment/evidence_intervention/config.py",
    "environment/evidence_intervention/decision_reward_replay.py",
    "environment/evidence_intervention/generate_interventions.py",
    "environment/evidence_intervention/inspection/cardinality.py",
    "environment/evidence_intervention/inspection/claim_comparison.py",
    "environment/evidence_intervention/inspection/decision_impact.py",
    "environment/evidence_intervention/inspection/evidence_affordances.py",
    "environment/evidence_intervention/inspection/history_reports.py",
    "environment/evidence_intervention/inspection/joint_constraints.py",
    "environment/evidence_intervention/inspection/publication_guard.py",
    "environment/evidence_intervention/inspection/state_conflicts.py",
    "environment/evidence_intervention/inspection/state_evidence.py",
    "environment/evidence_intervention/inspection/visible_claim_state.py",
    "environment/evidence_intervention/inspection/visible_history.py",
    "environment/evidence_intervention/orchestration/action_binding.py",
    "environment/evidence_intervention/orchestration/main_decision_contract.py",
    "environment/evidence_intervention/orchestration/reasoning_fidelity.py",
    "environment/evidence_intervention/output_layout.py",
    "environment/evidence_intervention/perturbation.py",
    "environment/evidence_intervention/publication.py",
    "environment/evidence_intervention/reporting/author.py",
    "environment/evidence_intervention/reporting/constraint_delivery.py",
    "environment/evidence_intervention/reporting/contract.py",
    "environment/evidence_intervention/reporting/faults.py",
    "environment/evidence_intervention/reporting/joint_delivery.py",
    "environment/evidence_intervention/reporting/review.py",
    "environment/evidence_intervention/reporting/validation.py",
    "environment/evidence_intervention/reporting/work_evidence.py",
    "environment/evidence_intervention/review_pipeline.py",
    "environment/evidence_intervention/rewards/decision_reward_state.py",
    "environment/evidence_intervention/rewards/orchestration_reward.py",
    "environment/evidence_intervention/runtime/atomic_faults.py",
    "environment/evidence_intervention/runtime/evidence_operators.py",
    "environment/evidence_intervention/runtime/evidence_planning.py",
    "environment/evidence_intervention/runtime/faults.py",
    "environment/evidence_intervention/scenario/candidate_exploration.py",
    "environment/evidence_intervention/scenario/contrast.py",
    "environment/evidence_intervention/scenario/counterfactual_candidates.py",
    "environment/evidence_intervention/scenario/observable_scenarios.py",
    "environment/evidence_intervention/scenario/round_sampling.py",
    "environment/evidence_intervention/scenario/scenario_generator.py",
    "environment/evidence_intervention/scenario/single_turn_selection.py",
    "environment/evidence_intervention/state_machine.py",
    "environment/evidence_intervention/storage.py",
    "environment/evidence_intervention/trajectory_builder.py",
    "environment/evidence_semantics/__init__.py",
    "environment/identifiers.py",
    "environment/input_validation.py",
    "environment/streaming.py",
    "environment/supervision/thinking/intervention.py",
    "environment/task_construction/authoring/backend.py",
    "environment/task_construction/execution/compiler.py",
    "environment/task_construction/execution/contextual_evidence.py",
    "environment/task_construction/execution/field_contract.py",
    "environment/task_construction/execution/field_scope.py",
    "environment/trajectory_synthesis/main/generation_meta.py",
    "environment/trajectory_synthesis/subagent/auxiliary_evidence.py",
    "environment/trajectory_synthesis/subagent/catalog_context.py",
    "environment/trajectory_synthesis/subagent/realize.py",
    "environment/trajectory_synthesis/subagent/report/author.py",
    "environment/trajectory_synthesis/subagent/report/contract.py",
    "environment/trajectory_synthesis/subagent/report/grounding.py",
    "environment/trajectory_synthesis/subagent/report/prompts.py",
    "environment/trajectory_synthesis/subagent/report/rendering.py",
    "environment/trajectory_synthesis/subagent/report/scope.py",
    "environment/trajectory_synthesis/subagent/report/validation.py",
    "environment/trajectory_synthesis/subagent/visible_evidence.py",
    "environment/typed_evidence.py",
)


def source_fingerprints(phase: str) -> dict[str, str]:
    """Hash the complete declared source set; missing files fail closed."""
    phase_sources = {"canonical": CANONICAL_SOURCES, "intervention": INTERVENTION_SOURCES}
    if phase not in phase_sources:
        raise ValueError("unknown_generation_phase")
    paths = SHARED_SOURCES + phase_sources[phase]
    if len(set(paths)) != len(paths):
        raise ValueError("duplicate_generation_source_path")
    return {name: file_digest(ROOT / name) for name in sorted(paths)}
