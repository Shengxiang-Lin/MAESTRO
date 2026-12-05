# Goal-aware Evidence Intervention

The intervention phase constructs a single reviewed next Main decision from
an immutable Canonical prefix, independently for two goal-impact partitions.

## Usage

```bash
python -m environment intervene-preserving --canonical-dir "$ROOT/canonical" \
  --target 500 --output-dir "$ROOT/goal_preserving"
python -m environment intervene-disrupting --canonical-dir "$ROOT/canonical" \
  --target 500 --output-dir "$ROOT/goal_disrupting"
```

Both commands use the same configuration schema and implementation.
Canonical inputs are `main/accepted_scenes.jsonl`,
`subagent/subtasks.jsonl` and `main/episodes.jsonl`. The corresponding
reviewed Main settings and provenance must match. Use `--capacity-only`
for a separate model-free candidate screening run and `--diagnostics`
for optional detailed projections. The complete private audit is owned by each
final journal entry; a combined `private/diagnostics/fault_alignment.jsonl`
is written only with `--diagnostics`. Production reward replay failure counts
are computed while reading journals, without a second in-memory audit bank.
Do not resume journals across changed
inputs, settings or source fingerprints. Intervention construction, Main review
and final witness replay require the current execution tool contract. Repair
requests always carry precise field scope, and final replay always verifies
operation, fields and public verification focus. Identifier validation uses
only the actual O1 prompt, not assignment or teacher-only metadata.

Private claim snapshots share one schema and privacy check with export and
the training evaluator; no redundant numeric schema version is emitted. Each intervention publishes
only the exact pre-action claim snapshot of its reviewed decision; earlier
cumulative states remain in the journal and optional diagnostics. Canonical
retains each supervised post-feedback round.
Reward snapshots retain their evaluator schema and must match the private
pre-action round before replay or publication. The complete terminal proof is
stored once in `goal_assessment`; `decision_context.completion_sha256` binds
that proof by a canonical JSON SHA-256 digest (null for no proof). Captured
contexts carrying the previous duplicated `completion` payload are rejected.
Scoring, goal-impact classification, and Thinking verify this binding. Reward
states no longer duplicate `len(actionable)` as `eligible_task_count` or the
context schema as `decision_semantics_version`. Episode and generation-manifest
semantics identifiers remain unchanged. Intervention manifests
must declare the current decision semantics at export.

## Observable evidence scenarios

| Scenario | Observable condition |
| --- | --- |
| I1 | Evidence insufficiency: incomplete or absent required delivery |
| I2 | Internal inconsistency: contradictory claims or work in one report |
| I3 | Constraint violation: delivered evidence violates an assigned constraint |
| II1 | Claim contradiction: comparable reports disagree |
| II2 | Dependency inconsistency: upstream/downstream handoff disagrees |
| II3 | Joint incompatibility: returned operands/results violate a shared relation |

These labels describe public observations, not hidden fault operations.
Omission, substitution, misbinding, misderivation and distortion are the
five configured mutation operators. One operation may realize more than
one observable issue. Private Gold or the injected fault alone cannot
certify a public witness.

## Decision contract

1. Validate the Canonical episode by replaying the received prefix.
2. Enumerate bounded atomic mutations of the latest returned feedback only.
3. Construct the observed claim and dependency state; identify public issues.
4. Evaluate goal-conditioned impact using the shared typed policy.
5. Review the modified Sub-Agent report and the pending Main action.
6. Replay the final public witness, bind the action and publish supervision.

All earlier reports and assignments remain unchanged. No future event,
newly executed repair or hidden fact can establish current recovery.

Goal-preserving admission requires a public invariance certificate and a
legal continuation or completion consistent with the Canonical decision.
Goal-disrupting admission requires a necessary publicly supported adaptation.
An unknown or unsupported impact is not an eligible positive. The two banks
share the simulator and admission rules but are independently sampled and
reviewed. A same-Scene/same-round pair is not a preference ranking.

### Evidence scope and support

Comparable claims must align in subject, attribute, observation scope and
value type. Repeated reports from the same origin are dependent evidence;
neither recency nor repeated wording establishes truth. Distinct origins
are required for independent corroboration.

Native compact assertions and typed relational context share field-level
consumer contracts. Omitted display fields, noncritical disagreements and
unchanged consumer projections can be nonblocking only when the received
evidence proves the relevant rows, keys and consumer obligations remain
usable. Unknown operators, ambiguous operands and unresolved critical
conflicts fail closed.

The public goal solver supports bounded source-free computation from
delivered operands, including explicit filters, projections, joins and
joint constraints. Multiple plausible public hypotheses must establish
the same requested goal before invariance is admitted. Mandatory real
specialist deliveries cannot be substituted by a derivable hidden value.
A private executable validator may veto a proof; it cannot supply
unobserved operands.

### Lifecycle

A disturbance can preserve an ordinary delegation or a valid completion,
or require a different delegation or renewed evidence acquisition. A
terminal answer is allowed only when sufficient public support and process
obligations are satisfied. The six scenario types do not constitute
independent quotas; their feasibility depends on actual evidence and the
Canonical decision point.

## Module ownership

| Module | Responsibility |
| --- | --- |
| `canonical_prefix.py` | Validate and reconstruct reviewed reference prefix |
| `runtime/` | Atomic mutations, execution and evidence requests |
| `scenario/` | Candidate feasibility, sampling, selection and contrast |
| `state_machine.py` | Own execution attempts, reports, versions and invalidations |
| `inspection/state_conflicts.py` | Discover public disagreements; maintain active conflict and repair scope |
| `inspection/observable_issues.py` | Project current six-class issue diagnostics |
| `inspection/contextual_issues.py`, `goal_support.py` | Inspect contextual anomalies and assess public goal support |
| `runtime/contextual_mutations.py` | Enumerate and apply atomic contextual report mutations |
| `reporting/context_acquisition.py` | Private source-provenance veto, separate from public inspection |
| `inspection/visible_claim_extraction.py`, `visible_claim_state.py` | Extract received claims and track source/dependency lineage |
| `../evidence_semantics/public_records.py` | Strict parsing of complete delivered records and closed public operands |
| `../evidence_semantics/claim_comparison.py`, `report_surface.py` | Compare visible claims and encode/parse cited public report surfaces |
| `inspection/joint_evidence.py`, `projection.py`, `joint_constraints.py` | Scalar/joint relations, identity-aligned row-set replay and candidate constraints |
| `task_construction/execution/program_ir.py` | Shared executable relation representation and serialization |
| `evidence_semantics/support.py` | Shared goal support and answer rendering |
| `../evidence_semantics/support.py` | Source-free goal replay, completion support and independent admission veto |
| `inspection/public_goal.py` | Comparison witnesses and controlled report mutations using shared goal replay |
| `inspection/goal_assessment.py`, `decision_impact.py` | Assess relevance and effect on the next decision; state evidence exposes nonblocking report impact |
| `../evidence_semantics/completion_contract.py` | Shared public completion rendering and reasoning validation |
| `../evidence_semantics/` | Shared goal support and decision admission |
| `reporting/` | Preserve actual WorkProduct and public witness through review |
| `orchestration/`, `review_pipeline.py` | Main action binding and review |
| `decision_reward_replay.py`, `rewards/` | Replay and private decision-local reward state |
| `generate_interventions.py` | Shared production orchestration |
| `publication.py`, `storage.py` | Accepted artifacts, journals and provenance |

Review and execution remain separate. Public reports must preserve the
realized evidence, not invent a witness for a hidden fault. Template or
fallback responses cannot count as reviewed production positives.

## Capacity and publication

`capacity.json` is the sole owner of target, capacity, review attempts and
target gaps (including the completion-round diagnostics); it identifies
whether it was written before or after review. `summary.json` owns publication
counts and scenario/lifecycle coverage, with `main_training_turns` as the
single accepted-decision count. Publication checks one Episode, one reviewed
turn and one claim snapshot per accepted candidate before writing artifacts.
Batch acceptance compares the independent capacity and summary records for
both partitions. Neither capacity-only nor diagnostic mode duplicates the
capacity report in the summary. Raw candidate trials are not independent
training samples. Capped capacity is a pre-review upper bound. Capacity-only
runs do not initialize intervention review models and never publish a
training bank.

Production publication retains the accepted decision, private Case and
reward snapshot, delivered claim history, signed journal and phase-owned
Thinking. Unified export independently verifies the resulting contracts.
The shared Thinking constructor uses the reviewed action and public evidence
rather than a new unconstrained reasoning generation call.

## Optional diagnostics

```bash
python -m environment.maintenance.audit_goal_contrast --batch-dir "$ROOT" \
  --output "$ROOT/goal_contrast.json"
python -m environment.maintenance.audit_recovery --batch-dir "$ROOT" \
  --limit 10 --output "$ROOT/recovery_audit.json"
```

Contrast compares independently accepted catalogs; it does not guide
admission or selection. Recovery diagnostics rehydrate the frozen decision,
bind the actual pending action and execute one subsequent batch on an
isolated state. An alternative recheck requires an existing eligible
public conflict peer. Optional model review uses `--review-config`.
Neither tool changes original training decisions, labels or journals.

The production unit remains a single next decision, not an entire
multi-round recovery rollout. Historical proof helpers needed by these
diagnostics and regression fixtures remain internal. Earlier implementation
variants can be reproduced from their matching Git revisions.
