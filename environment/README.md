# MAESTRO Environment

Executable task construction, canonical trajectory synthesis and goal-aware
evidence intervention for training evidence-aware multi-agent orchestration.

## Workflow

| Phase | Package | Command | Output |
| --- | --- | --- | --- |
| Task construction | `task_construction` | `construct-tasks` | `tasks/` |
| Canonical synthesis | `trajectory_synthesis` | `synthesize-trajectories` | `canonical/` |
| Evidence intervention | `evidence_intervention` | `intervene-preserving`, `intervene-disrupting` | `goal_preserving/`, `goal_disrupting/` |

Unified export and maintenance are supporting operations, not generation
phases. The two intervention partitions share one implementation and consume
the same immutable Canonical bank independently.

## Quick start

The batch runner performs a read-only production preflight before creating the
batch directory: it validates the active YAMLs, checks the YAGO source inventory,
and verifies configured Author/Critic model IDs through `/models`. Capacity-only
runs skip intervention model probes. To check readiness separately, run
`python -m environment.maintenance.preflight --questions 50`.


Run from the repository root. Make the YAGO corpus available at
`data/world-source/YAGO-4.6` and start the configured OpenAI-compatible
Author/Critic model service (default `local-qwen3.5-9b-1` at
`http://127.0.0.1:8809/v1`). See the four production YAMLs in
[configs](configs/README.md) for model endpoints, concurrency and budgets.

```bash
# Real-model pilot; fresh output directory.
bash environment/run_batch.sh environment/data/pilots/production_verified_50 50 250 250 --parallel-interventions

# Full production after validating the pilot.
bash environment/run_batch.sh environment/data/batches/final_500_10000 500 5000 5000 --parallel-interventions
```

The first budget counts candidate problems, not guaranteed reviewed Scenes.
The other two count accepted next decisions, not review attempts or complete
recovery episodes. Both partitions must reach their respective targets for
batch acceptance. Parallel review is optional and does not change selection
rules. Review-model outcomes can remain nondeterministic. The final
`acceptance.json` reports actual reviewed/constructed/deterministically eligible
Decision counts, completion fractions and Thinking review reasons per source
under `supervision_readiness_by_source`. This diagnostic is not the final
SFT sample count: training additionally applies target-safety checks and its
own Scene split, sampling and optional Canonical inclusion. No fixed minimum
completion ratio is imposed.

For a structural capacity preflight, pass `--capacity-only` instead of
`--parallel-interventions`. Task and Canonical generation still use review
models; intervention capacity screening does not. This mode does not publish
intervention training decisions or create Unified. Capacity directories must
not be reused as production publication directories.

### Individual commands

```bash
ROOT=environment/data/batches/final_500_10000
python -m environment construct-tasks
python -m environment synthesize-trajectories
python -m environment intervene-preserving
python -m environment intervene-disrupting
python -m environment.data_export --batch-dir "$ROOT" --summary
python -m environment.maintenance.validate_batch --batch-dir "$ROOT" \
  --questions 500 --disrupting-target 5000 --preserving-target 5000 --output "$ROOT/acceptance.json"
```

Use explicit input/output overrides for a different batch root. The fresh
batch runner refuses an existing root. Stage-level resume requires matching
signed inputs, settings and source code; never bypass the fingerprint checks.

## Design contracts

### Task construction

An executable ProblemSpec defines the World, typed Goal Plan, source
permissions, Macro DAG and Gold Answer. The program is replayed before
publication. Author/Critic review changes only the question language, never
the executable facts or answer. YAGO supplies structural motifs. Media
observations are simulated textual evidence, not real decoded media; already
provided notes are distinguished from deferred source observations. Public
identification field names may be requested, but actual hidden clue values
must not be disclosed. See [Task Construction](task_construction/README.md).

### Canonical synthesis

One configuration owns deterministic Macro execution, reviewed Sub-Agent
feedback and reviewed Main decisions. Only accepted Scenes are published.
Dispatch uses dependency-ready obligations; public evidence and typed
goal-support checks determine whether completion is legal. A mandatory
specialist delivery cannot be replaced by a hidden value. The exact native
Orchestra-o1 prompt/history renderer is used with the configured masked
specialist. Author and Critic share transport, not their review contracts.
See [Trajectory Synthesis](trajectory_synthesis/README.md).

### Evidence intervention

Exactly one atomic perturbation is applied to the most recent delivered
feedback batch of a reviewed Canonical prefix. Earlier assignments and
reports are immutable; future feedback cannot certify a decision. The
six observable issue types are distinct from the five mutation operators.

Goal-preserving decisions require a public invariance proof; goal-disrupting
decisions require a publicly supported adaptation. Unknown impact is excluded.
Completion can remain legal after a nonblocking anomaly or independent
public derivation, but missing critical operands, unresolved dependencies
and mandatory source deliveries fail closed. Source scope, actual claim
lineage, field consumer roles and typed joint constraints determine which
evidence matters. Gold is a separate private admission veto, not a source
of public evidence.

The target is one reviewed next decision, not proof of eventual global
recovery. Optional bounded recovery diagnostics are not training publication.
See [Evidence Intervention](evidence_intervention/README.md).

### Supervision and export

Each accepted decision receives public-grounded structured Thinking after
review. The shared constructor renders Goal Impact Assessment, Evidence
Assessment and Action Decision using only the received evidence and reviewed
action contract. `requires_review` is not an eligible Thinking target.
No fallback/template result is silently promoted to a reviewed LLM positive.

Unified joins the three sources by decision identity, verifies prompt/action
hashes, retains private evaluator artifacts separately and publishes an
unsplit dataset. Same-round clean/fault pairs are different contexts, not
ranked preferences. Scene-level splits and SFT/GRPO selection belong to
the training layer. See [Unified Dataset](data_export/README.md).

## Package ownership

```text
environment/
  task_construction/      # Planning, grounding, execution, question review
  trajectory_synthesis/   # Reviewed Sub-Agent and Main trajectories
    subagent/
    main/
  evidence_intervention/  # Candidate simulation, review, replay, publication
    runtime/
    scenario/
    inspection/
    reporting/
    orchestration/
    rewards/
  evidence_semantics/     # Shared public parsing, goal replay, support certificates and decision context
  supervision/            # Teacher task progress, decision labels, readiness and Thinking
  data_export/            # Unified Cases, decisions, supervision view and private context
  maintenance/            # Read-only diagnostics and acceptance
  authoring/              # Shared LLM client construction
  configs/                # Production YAMLs
  tests/                  # Offline regression and smoke tests
  console.py              # Compact console reports
  persistence.py          # Strict JSONL and atomic file writes
  streaming.py            # Ordered durable generation journals
  run_batch.sh            # Production workflow
```

Shared proof rules remain separate from prose review and private Gold checks.
Historical low-level helpers that remain necessary for bounded recovery
diagnostics or pre-typed regression fixtures are not production CLI options.

## Output contract

```text
BATCH/
  tasks/
    constructed/scenes.jsonl
    questions/scenes.jsonl
    summary.json
    quality_report.json
  canonical/
    subagent/subtasks.jsonl
    main/accepted_scenes.jsonl
    main/episodes.jsonl
    main/main_turns.jsonl
    summary.json
  goal_preserving/
    summary.json
    capacity.json
    manifest.json
  goal_disrupting/
    summary.json
    capacity.json
    manifest.json
  unified/
    manifest.json
    quality_report.json
    cases.jsonl
    decisions.jsonl
    views/
    private/
  acceptance.json
```

This is the main layout, not an exhaustive list of required replay artifacts.
Phase-owned Thinking, signed journals, private reward states and claim
snapshots remain required. Optional detailed diagnostic projections are
enabled using `--diagnostics` where exposed; change this setting only on a
fresh run. Parallel intervention logs are written under `BATCH/logs/`.

## Validation and training handoff

```bash
python -m environment.data_export.audit --output-dir "$ROOT/unified" \
  --require-production --output "$ROOT/dataset_audit.json"
python -m environment.maintenance.audit_lifecycle --input-dir "$ROOT/unified" \
  --output "$ROOT/lifecycle_audit.json"
python -m environment.maintenance.audit_tool_coverage --input-dir "$ROOT/unified" \
  --output "$ROOT/tool_coverage.json"
python -m environment.maintenance.audit_input_contract \
  --output "$ROOT/input_contract.json"
```

Production logs display compact summaries; full reports retain detailed
metadata, provenance and diagnostic explanations. Without an explicit report
output option the standalone audit commands retain JSON stdout. The strict
gate checks published counts, coverage, reviewed actions and integrity,
not semantic correctness of every reasoning target or trained policy accuracy.
Inspect lifecycle balance, Thinking quality and effective token lengths before
training. See [Maintenance](maintenance/README.md).

Publication requires matching source fingerprints and the current data contract.
After refactoring, generate a fresh complete batch with the final revision;
do not migrate obsolete source manifests or resume older journals. The complete
constructor digest map remains part of the manifest. Canonical and Intervention
use `generation_manifest.py` as the single owner of shared and phase-specific
source dependencies, and both record `source_code_sha256` keyed by
repository-relative source paths. Manifest initialization and exact resume
validation use the same persistence helper; existing outputs without a valid
current manifest are rejected.

## Tests

```bash
python -m environment.tests
```

The suite checks package discovery, executable replay, public/private
boundaries, action and evidence contracts, Thinking, publication and
production routing. See [Tests](tests/README.md) for targeted suites.

Implementation history and retired variants are available in Git history.
This document describes the maintained production workflow.

### Structured Thinking implementation

`supervision/thinking/` owns the deterministic constructor, visible context,
evidence relations, progress, witnesses and intervention-impact rendering.
Import functions from their owning modules. Constructor manifests use the
current physical source paths and hashes; retired flat source identities are
not supported. Regenerate the complete dataset with the final code revision.
New publication rejects mismatched constructor hashes; incomplete journals
from an older revision must not be resumed using the new code.

All production Environment Author/Critic requests explicitly disable model-native
Thinking (`enable_thinking: false`) in the four YAML files. Question/Scenario
use 2048 output tokens; Sub-Agent/Main use 4096. This is independent of the
structured Thinking supervision constructed for accepted decisions. Do not enable
model-native Thinking during Environment production. Preflight sends a real JSON completion for each
unique endpoint/model/Thinking/budget/timeout policy after checking the inventory.
The probe consumes a small model request; it does not publish training data.
Question review aborts on three consecutive backend-only rejected questions;
semantic Guard/Critic rejections are not a system-failure trigger. A fresh batch
root is required after changing review generation settings.
