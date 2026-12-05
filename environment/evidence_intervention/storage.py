"""Intervention journal persistence and source-signed generation manifests."""
from __future__ import annotations

from pathlib import Path

from environment.persistence import file_digest, write_json_atomic, write_jsonl_atomic as _atomic_jsonl
from environment.evidence_semantics.policy import SEMANTICS_VERSION


def _atomic_json(path: Path, value) -> None:
    write_json_atomic(path, value, compact=True, trailing_newline=True)


def generation_signature(inputs: tuple[Path, ...], settings: dict) -> dict:
    """Fingerprint the source files and frozen inputs for journal resume."""
    directory = Path(__file__).resolve().parent
    code_files = (
        "../evidence_semantics/__init__.py", "../evidence_semantics/policy.py",
        "../evidence_semantics/support.py", "../evidence_semantics/decision.py",
        "../evidence_semantics/completion_contract.py", "../evidence_semantics/support_trace.py",
        "../evidence_semantics/alternatives.py", "../evidence_semantics/diagnostics.py", "../evidence_semantics/materialized_support.py", "../evidence_semantics/rationale_claims.py",
        "runtime/faults.py", "runtime/atomic_faults.py", "reporting/faults.py",
        "scenario/scenario_generator.py", "scenario/round_sampling.py",
        "scenario/candidate_exploration.py", "scenario/counterfactual_candidates.py",
        "scenario/observable_scenarios.py",
        "scenario/single_turn_selection.py", "scenario/contrast.py",
        "inspection/evidence_affordances.py", "inspection/goal_assessment.py",
        "inspection/public_goal.py", "inspection/decision_impact.py", "orchestration/reasoning_fidelity.py",
        "inspection/history_reports.py", "inspection/visible_history.py", "inspection/visible_claim_state.py",
        "inspection/visible_claim_extraction.py",
        "inspection/joint_evidence.py", "inspection/joint_constraints.py",
        "inspection/public_records.py",
        "inspection/projection.py", "inspection/goal_rows.py",
        "reporting/constraint_delivery.py",
        "inspection/cardinality.py",
        "reporting/joint_delivery.py",
        "inspection/claim_comparison.py",
        "orchestration/main_decision_contract.py",
        "reporting/contract.py", "reporting/surface.py",
        "orchestration/action_binding.py",
        "runtime/evidence_planning.py",
        "rewards/decision_reward_state.py",
        "rewards/orchestration_reward.py",
        "reporting/validation.py",
        "reporting/work_evidence.py",
        "inspection/publication_guard.py",
        "state_machine.py", "reporting/author.py",
        "inspection/state_evidence.py", "inspection/state_conflicts.py",
        "inspection/conflict_detection.py", "inspection/observable_issues.py",
        "canonical_prefix.py",
        "trajectory_builder.py", "generate_interventions.py",
        "publication.py", "storage.py", "output_layout.py", "../identifiers.py",
        "../streaming.py", "perturbation.py",
        "reporting/review.py", "review_pipeline.py", "decision_reward_replay.py",
        "runtime/evidence_operators.py",
        "../task_construction/execution/compiler.py",
        "../task_construction/execution/program_ir.py",
        "../trajectory_synthesis/main/prompt_renderer.py",
        "../trajectory_synthesis/main/trajectory_builder.py",
        "../trajectory_synthesis/main/action/delegation.py",
        "../trajectory_synthesis/main/action/completion.py",
        "../trajectory_synthesis/main/action/prompts.py",
        "../trajectory_synthesis/main/action/assignment.py",
        "../trajectory_synthesis/main/action/review.py",
        "../trajectory_synthesis/main/action/validation.py",
        "../trajectory_synthesis/main/action/contract.py",
        "../decision_supervision.py", "../input_validation.py", "../persistence.py", "../schema.py",
        "../authoring/clients.py", "../task_construction/authoring/backend.py",
        "../task_construction/execution/field_scope.py",
        "../task_construction/execution/field_contract.py",
        "../trajectory_synthesis/main/generation_meta.py",
        "../trajectory_synthesis/subagent/report/author.py",
        "../trajectory_synthesis/subagent/report/prompts.py",
        "../trajectory_synthesis/subagent/report/contract.py",
        "../trajectory_synthesis/subagent/report/rendering.py",
        "../trajectory_synthesis/subagent/report/validation.py",
        "../trajectory_synthesis/subagent/report/grounding.py",
        "../trajectory_synthesis/subagent/report/scope.py",
        "../trajectory_synthesis/subagent/report/surface.py",
        "../trajectory_synthesis/subagent/visible_evidence.py",
        "../trajectory_synthesis/subagent/auxiliary_evidence.py",
        "../trajectory_synthesis/subagent/catalog_context.py",
        "../typed_evidence.py",
        "inspection/contextual_issues.py", "inspection/goal_support.py",
        "runtime/contextual_mutations.py", "reporting/context_acquisition.py",
        "../supervision/thinking/intervention.py",
        "../task_construction/execution/contextual_evidence.py",
        "../trajectory_synthesis/subagent/realize.py",
        "config.py",
        "../../orchestra/base_main_agent.py",
    )
    return {
        "version": "maestro.untrusted.single_turn_v1",
        "decision_semantics_version": SEMANTICS_VERSION,
        "input_sha256": [file_digest(path) for path in inputs],
        "source_code_sha256": {
            name: file_digest(directory / name) for name in code_files
        },
        "settings": settings,
    }
