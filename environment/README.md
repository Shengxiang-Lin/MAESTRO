# MAESTRO Environment

Three functional phases:

| Phase | Python package | CLI |
|---|---|---|
| Executable Task Construction | task_construction | construct-tasks |
| Canonical Trajectory Synthesis | trajectory_synthesis | synthesize-trajectories |
| Goal-aware Evidence Intervention | evidence_intervention | intervene-preserving / intervene-disrupting |

The two intervention entry points share one simulator and differ only in the
requested goal-impact partition. Both commands accept the same CLI options and
independent YAMLs with identical schemas, including `input.canonical_dir`.
Data export and maintenance are supporting
operations. New batch directories are tasks, canonical, goal_preserving and goal_disrupting. Serialized sample labels and identity/schema versions remain stable for replay. Existing generated
files are not moved; code-signature-bound incomplete journals must not be
resumed across this source migration unless their existing checks permit it.


The maintained data workflow has **three functional phases and four YAMLs**:

| Phase / partition | Command | Canonical YAML | Output |
| --- | --- | --- | --- |
| Task construction | `construct-tasks` | `task_construction.yaml` | `tasks/` |
| Trajectory synthesis | `synthesize-trajectories` | `trajectory_synthesis.yaml` | `canonical/` |
| Evidence intervention / preserving | `intervene-preserving` | `goal_preserving.yaml` | `goal_preserving/` |
| Evidence intervention / disrupting | `intervene-disrupting` | `goal_disrupting.yaml` | `goal_disrupting/` |

Question generation builds an executable Scene, World and Macro DAG. **One trusted
stage** then runs the deterministic Macro Oracle, generates independently
reviewed Sub-Agent feedback and builds fully reviewed, dependency-safe clean
Main trajectories. Benign and Untrusted independently use the same atomic intervention simulator on the newest feedback batch of the original clean trajectory. Both classify Main-observable I1/I2/I3/II1/II2/II3 issues; Benign accepts proven nonblocking issues with unchanged legal dispatch, while Untrusted accepts goal-disrupting issues requiring adaptation. Unknown impact is excluded. Current nonblocking proofs cover unused-field omission, narrow within-report display-attribute disagreement, and localized same-claim display disagreement across reports when both endpoints have no live consumer of the disputed field. For I3, II2 and II3, a shared public relational replay also proves an unchanged consumer projection when a complete source-free multi-column handoff retains the same explicit identity, has exactly one changed field, and all consumers use only unchanged fields. Explicitly delegated filters, projections and joins are supported; ambiguous or incomplete operands and critical fields remain blocking. Source-free fabricated claims can use real same-field distractors from delivered parent relations. These are narrow proof paths, not a guarantee of six-family production capacity. With a goal-specific partition, candidate enumeration uses localized mutation fields and conservative consumer contracts to prioritize likely noncritical or critical evidence before the round cap, reserving exploratory slots for unknown/opposite hints. Hints are diagnostics only, never training labels. The original enumeration slot and fault seed remain unchanged for the same candidate universe.

## Run a canonical 500-candidate batch

First run the real-model pilot on a fresh root:

```bash
bash environment/run_batch.sh environment/data/pilots/phase_pilot_50_250_250 50 250 250
```

The runner ends with the strict production acceptance gate. Alternatively,
use `--capacity-only` with a fresh root to generate
reviewed Canonical data and screen both partitions without intervention
language review, publication or training. Capacity diagnostics are saved
separately and can be followed by production intervention on the same
Canonical bank. Review capacity before scaling to explicit production budgets. See
[configs/README.md](configs/README.md) for resume instructions and validation.

From the repository root, with the YAGO corpus and the local
`local-qwen3.5-9b-1` OpenAI-compatible endpoint at
`http://127.0.0.1:8809/v1` available:

```bash
python -m environment construct-tasks
python -m environment quality
python -m environment synthesize-trajectories
python -m environment intervene-preserving
python -m environment intervene-disrupting
python -m environment.data_export --batch-dir environment/data/batches/final_500_10000
```

`quality` is a read-only Question audit, not a generation stage.
Inspect each `summary.json` and accepted counts before proceeding.
A target of 500 is the candidate-ProblemSpec cap, not a guaranteed number
of accepted reviewed Scenes. Untrusted `target_main_turns` is a positive
decision budget, not a promise of eventual global recovery.

## Generation layout

```text
environment/
  task_construction/     # Goal, World, MacroGraph, execution and quality
  trajectory_synthesis/  # Canonical evidence and Main trajectories
    config.py
    generate.py
    subagent/
    main/
  evidence_intervention/ # Shared simulator, goal impact and decision review
    config.py            # Shared configuration and runner for both partitions
    runtime/
    scenario/
    inspection/
    reporting/
    orchestration/
    rewards/
  configs/
  maintenance/
  tests/
  console.py             # Common CLI status and summary
  authoring/clients.py   # shared LLM Author/Critic client construction
  persistence.py         # strict JSONL reader, file hashes, atomic publication
  streaming.py           # durable ordered generation journals
  supervision/          # decision labels and structured Thinking
  data_export/           # canonical/intervention Cases, decisions and same-round pairs
```

`trajectory_synthesis/subagent/` and `trajectory_synthesis/main/` are **internal steps of the same
canonical trajectory synthesis phase**, not separately configured public workflow stages. Their
private journals stay separate for checkpoint/resume and strict rejection
diagnostics. Under `final_500_10000/canonical/` they publish
`subagent/subtasks.jsonl` and `main/{episodes,main_turns,accepted_scenes}.jsonl`.
Both benign and untrusted independently consume these exact reviewed canonical outputs; neither consumes the other. Both replay deterministic evidence to verify the clean reference.

## Shared LLM framework, different review contracts

`environment.authoring.clients.review_clients()` constructs the same
OpenAI-compatible Author and independent Critic transport for the trusted
Sub-Agent and Main contexts, with separate temperature/token budgets.
The low-level JSON transport already serves the question and untrusted
generation routines. **Prompt and Guard logic remain context-specific**:

- Sub-Agent review must preserve the exact operator WorkProduct, values,
  associations and source FactRefs.
- Main review must preserve the frozen DAG routing, task scope, authorized
  tools and only Main-visible evidence.
- Untrusted review must preserve the actual injected fault and cannot
  fabricate a public witness or expose private Oracle labels.

No fallback or template output is promoted to a reviewed LLM positive.
Both trusted internal steps retain their independent Author/Critic logs.
Do not resume old code-signature journals after this refactor; use a fresh
output directory.

The canonical exporter writes a compact pair index and supervision metadata.
Decision IDs use `trusted:`, `benign:` and `untrusted:`; pair fields use
`trusted_decision_id` and `untrusted_decision_id`. Source subsets are filters
on decisions.jsonl. Training/evaluation splits must be disjoint by Scene.

The unified exporter requires the matching accepted Trusted Scene bank and reviewed
Sub-Agent reports, publishes private claim/evidence products in one pass, and
rejects mismatched renderer hashes. Historical sidecar-attachment commands and
the standalone DA-GRPO converter are retired. Use new output directories for new runs.

For all default settings, see [configs/README.md](configs/README.md).

## Final dataset target

The intended production batch is 500 candidate questions with 5,000 reviewed goal-preserving and 5,000 reviewed goal-disrupting next decisions (not full recovery trajectories). Use explicit runner budgets: `bash environment/run_batch.sh environment/data/batches/final_500_10000 500 5000 5000`. Standalone YAML defaults use the same 500 / 5,000 / 5,000 production budgets; explicit CLI overrides remain supported. Canonical synthesis consumes up to 500 accepted Scenes. Check `main_training_turns` and `global_target_main_turns` before exporting. Each accepted fault Case links its clean Case by `clean_case_id` and stores the faulty prefix plus next action in `untrusted.episode`; the decision pair view links the same Scene and round. Several fault Cases may share one clean episode. Use a fresh batch root; numbered legacy generation paths are not resumed under the new layout.

## Production outputs and diagnostics

Untrusted generation publishes only required public labels, evaluator state,
replay inputs, journals and concise summary by default. Enable
`--diagnostics` (or YAML `generation.diagnostics: true`) for additional
engineering views in `private/diagnostics/`. The choice is frozen in the
run manifest; use a fresh output directory when changing it. Canonical
unified export and Thinking construction continue to verify the required
files. Use `python -m environment.data_export.supervision_quality` for
read-only supervision statistics; the temporary Pilot retry CLI is retired.
Only the current dataset contract is supported. Use a fresh batch root.

## Phase-owned reasoning supervision

Trusted Main, Benign and Untrusted each publish a compact Thinking sidecar after reviewed decisions. Unified Export joins them by decision ID and verifies exact prompt/action hashes. Stage 1/Stage 2 sample selection belongs in train_maestro. The 10,000 target is a reviewed next-decision budget, not guaranteed yield; inspect the published gap and scenario coverage before training.

## Validation

New Unified exports require all participating Thinking stages to use the current complete
constructor source digest map, and retain that map in the Unified manifest.
Production integrity checks require the current Case/Pair layout and all
private and supervision sidecars. To audit a frozen production dataset without
regeneration, use `python -m environment.data_export.audit --output-dir PATH --require-production`.
Minimal generic record fixtures remain supported by the base audit; they are
not accepted by the production gate or production training-data loaders.
DA-SFT, DA-GRPO and MAESTRO preparation all require the current production
contract. The default source is the canonical 500 / 10,000 batch; pass an
explicit source for Pilot preparation. Archived constructor hashes are verified
structurally without requiring equality to the current checkout.

Run the regression suite from the repository root:

```bash
python -m environment.tests
```

Tests are organized by Question, Trusted Main/Sub-Agent, Untrusted,
supervision, export, infrastructure and integration. The regression runner
uses canonical package imports, checks every test module is discovered,
and rejects duplicate test IDs. Smoke and question-validation CLI entry
points and shared fixtures retain their existing locations. See
[tests/README.md](tests/README.md) for targeted runs.

Shared JSONL inputs require one UTF-8 JSON object per nonblank line.
Malformed records report the file and physical line number. Readers support
record limits and optional byte-based progress without a pre-counting pass.

Use the current, read-only quality tools:

```bash
ROOT=environment/data/batches/final_500_10000
python -m environment.maintenance.audit_supervision --input-dir "$ROOT/unified"
python -m environment.maintenance.validate_batch --batch-dir "$ROOT" --questions 500 --target 5000 --benign-target 5000
```

The Environment has three functional generation phases; evidence intervention has two independently sampled goal-impact partitions. Default Benign candidates are separately audited in goal_preserving/manifest.json and the intervention journal and admitted to Unified only after deterministic replay of the modified prefix, legal decision state, review contract and Thinking. Every decision carries sample_type (canonical, benign, untrusted), while the original clean/fault pair view remains unchanged. The acceptance gate reports the benign accepted-decision target gap and rejects an empty or inconsistent admitted bank. Unified Export and
validation are not additional stages. Previous data formats and generation
checkpoints are not supported; preserve them separately and regenerate in a
fresh directory. Code symbols and serialized identifiers use functional names.

### Capacity-only preflight

Use the same independent Benign and Untrusted entrypoints with `--capacity-only`, separate fresh output directories and the same reviewed Canonical bank. This stops after evidence simulation and candidate screening, initializes no review clients, and writes `capacity.json` (`before_review`) and `summary.json` with `publication_status: not_published`. It retains signed evidence journals for reproducibility and never exports training turns. `realized_scenario_partitions` counts raw trials; `capacity.eligible_by_scenario` counts unique eligible candidates before the shared per-round cap. `capped_capacity` is a pre-review upper bound, not an acceptance guarantee. Capacity outputs must not be reused as production publication directories.

Complete-to-complete invariance is admitted only when the existing public terminal rederivation independently establishes the identical canonical answer, covers the actual terminal anomaly, and has no other unresolved conflict or pending action. This is a bounded terminal-calculation proof, not arbitrary completion equality.

### Evidence opportunity audit and record context

`python -m environment audit-evidence-opportunities --scenes ROOT/canonical/main/accepted_scenes.jsonl --reports ROOT/canonical/subagent/subtasks.jsonl --output ROOT/evidence_opportunities.json` replays the frozen scene without any model call. It distinguishes source schema, actually acquired fields, selected supporting observations, handoff fields and consumer requirements. The private per-Macro report includes potential display-attribute context and actual acquired alternatives. New Trusted report generation can retain up to two cited display attributes from a singleton selected directly acquired record, without changing Result, output schema, task DAG or answer. The public parser recognizes the context as cited Summary claims, not additional required handoff fields. Existing Canonical inputs are immutable; regenerate Trusted reports in a fresh directory to materialize the new context. This first step does not yet add new anomaly kernels or claim six-family Benign capacity; opportunity counts are not admission proofs.

### Typed relational evidence diversity

New Question specs deterministically select attendance, timeline or coverage contracts per subject type. These use categorical, date, integer and set attributes, with ordering/subset constraints, reference equality, sum/date-gap/intersection relations. The historical fixed page/revision catalog construction has been retired; new production uses typed relational evidence. Native project/event names, year and status are retained only from actual directly acquired source observations; no unavailable native value is inferred from another report. Typed public records declare their relation contract. Shared anomaly detection interprets the typed operators rather than a fixed page-count field list. Nonblocking impact is verified on the affected relation's fields against the goal program, question and actual downstream contracts. A failed contextual invariance proof abstains rather than implying a necessary repair. This improves semantic diversity, but matched goal-changing counterfactuals using the exact same native attribute and public surface require separate generation/coverage verification.

### Macro/source field contracts

`execution/field_contract.py` derives source-specific execution, handoff, constraint, decision-required and optional columns from frozen operator schemas and lineage, without introducing a separate fact graph. Projection renames, key and shared-column equality, filter, sort tie-breaking and uniqueness are covered; unknown computations conservatively consume all inputs. Typed contextual perturbation sampling and nonblocking proof use the same scoped role analysis, with same-subject cross-source vetoes and explicit question references. The actual public witness, complete goal handoff, acquisition validation and final next-decision invariance remain mandatory. The read-only `audit-evidence-opportunities` command reports private `field_contract_counts` and per-Macro field contracts. These schema-column counts are not acquired evidence counts or Benign capacities. Existing legacy catalog proofs and other anomaly admission paths remain conservative. Required/unknown roles are not automatic disruptive labels.

### Unified field-impact verification

Existing omission, display-conflict and projection proofs retain their public witnesses and now additionally check scoped consumer contracts. A new bounded positive contextual disruption proof supports a native scalar I2 contradiction crossing an explicitly issued local filter threshold. It requires a cited directly acquired record, unchanged typed handoff, a real source-column constraint and a selected repair focused on the disputed attribute. Required field membership alone, same-side conflicts, hidden-only constraints or unsupported comparisons do not certify a disruptive label. This is not general counterfactual equivalence or complete six-family native-field contrastive coverage.

### Decision-time goal supervision

Current evidence-intervention labels and Thinking are single-step supervision, based on the exact received history and explicit goal obligations. The unified Thinking constructor uses Goal Impact Assessment, Evidence Assessment and Action Decision for all sources. No extra terminal-only intervention scheme is used. Directly acquired context is eligible at any lifecycle position. Re-run a fresh Canonical bank and both capacity screens after changing these report or constructor contracts; existing exported datasets are not silently rewritten. Inspect terminal scene coverage and blocker categories before scaling to the intended 500 candidate questions and 5,000 reviewed decisions in each impact partition.

## Shared received-evidence decision semantics (v2)

`evidence_semantics/` owns the capability policy, public goal-support proof and
one-step `DecisionContext`. The existing Goal Plan, Program IR, report parsers,
provenance and field contracts remain authoritative. No second World or
LLM-written truth graph is introduced.

Execution outcomes and evidence disputes are separate: a failed delivery stays
failed in `Attempt`, while a completed delivery can carry a version-bound
`evidence_diagnostics` dispute. Sufficient public operands may justify completion
without registering a synthetic terminal execution. Generation and reward replay
both call `analyze_decision()` and `capture_context()`; v2 canonical reward
export uses the same context without synthesizing terminal execution. Canonical
and intervention completion share bounded public evidence rendering. Reward and Thinking consume
the same serialized context. Before Main language review, the final reviewed
Sub-Agent reports rebuild the decision context and observable scenario. Main
review and publication then freeze and reproduce that final proof. If both a
report-local and joint witness exist, all tags are retained and a supported
non-II3 primary is used; mixed evidence is never mislabeled as pure II3.

The default `bounded_public_ir.v2` policy admits source-free typed derivations
with at most 32 operators, 512 rows per input and 4096 intermediate rows. Join work
is bounded before execution. Capability is independent of computational
sufficiency and of the legacy `main_local_recommended` scheduling hint. Source
acquisition, missing operands, ambiguous bindings and unsupported programs never
become local calculations. Explicit `required_delivery` process obligations
remain mandatory even if the output value is already derivable.

`solve_public_goal()` reads only received Results and the frozen operation
contract. `validate_public_goal()` is a separate private admission veto; World,
Gold and unexecuted sources never supply operands or select a public hypothesis.
For explicit source-bound typed numeric or ISO-date scalar contradictions, a bounded joint replay
checks all combinations of the reported alternatives (at most 16 hypotheses).
Identity/association fields are excluded; exact cited record binding is mandatory.
Thinking independently rebinds the actual visible reports and recomputes this
proof before describing a dispute as nonblocking. Completion language Author
and Critic receive the same public derivation, derived outputs and unresolved
alternatives; the latter must remain explicitly anchored in the authored text.
Every required issue must be
covered. This is a closed received-alternative
proof, not arbitrary uncertainty inference, general source arbitration or a
claim that one reporter is true.

Impact partitioning checks the frozen action against the received-state
contract. A teacher's repair preference alone does not establish disruption;
optional shortcuts and unsupported comparisons remain unclassified. Completion
proofs are bound to the actual anomaly owners/fields. Evidence coverage is counted
by the union of obligation IDs; duplicate producers cannot manufacture parallel
credit for the same obligation.

Fresh manifests hash the shared implementation and record the decision-semantics
version. New canonical episodes record their semantics version and can omit redundant terminal delegation. Frozen older
canonical references retain their original schedule when independently checked;
using them for before/after diagnostics does not make their old action policy a
new training reference. Existing published files are never relabeled in place.
Use fresh canonical/intervention/export directories for production.

The first implementation unifies decision evaluation on existing task structures.
It does not introduce new redundant acquisition tasks, general OR proof search,
arbitrary task slicing or multi-round recovery publication. Diagnostic comparison,
capacity screens and bounded real-model review artifacts for this change live in
`environment/data/dev_goal_context_v2/`; capacity and review diagnostics are not
published training data.

### Process obligation contract

Explicit required-delivery entries are part of the frozen Task Plan hash. The shared contract rejects malformed, duplicated or unknown task owners before generation/replay. A mandatory delivery must be actually received, usable and free of unresolved discrepancies; local answer derivation is not a substitute. Once fulfilled, an independent scalar dispute can still be proved goal-invariant. No new mandatory delivery tasks are sampled by this change; a future production question using these obligations must state the corresponding requirement publicly. Regression fixtures recompile a new frozen Scene rather than mutating an audited one. Historical replay adapters remain only for existing references, pending removal after the new bank is validated. Do not edit existing published datasets in place.

### Production entrypoint consolidation

The canonical CLI and batch runner always use the shared v2 goal-resolution policy. The experimental public-goal-resolution CLI/YAML switch is removed; a fresh batch requires no extra flag. New typed canonical synthesis checks analyze_decision before every delegation and before completion, updating the same incremental ExecutionState only with actually returned reports. Reference waves remain a frozen teacher proposal; an already satisfied goal, repair requirement or non-ready wave is rejected before language authoring rather than silently rewritten. Reward replay shares the dispatch guard. Historical reference schedules are unaffected. Local derivation and actual complete terminal delivery are two explicit support routes, both subject to public parsing and a separate private admission veto. A source-dependent terminal must really return its answer. Unparseable or disputed required output is rejected rather than reconstructed from hidden WorkProducts. Historical frozen-reference replay is isolated from the normal generation configuration; low-level compatibility helpers are still retained for old fixtures and read-only comparison. Fresh production capacity and review must be validated before deleting these adapters entirely.

Completion admission is owned by `evidence_semantics/support.py`. The inspector `goal_assessment.py` retains shared public field-impact proofs, witness binding and completion rendering. Historical terminal shortcuts live in `evidence_intervention/inspection/historical_completion.py` and are restricted to pre-typed regression fixtures. The redundant typed terminal-rederivation and single-claim invariance adapters have been removed; current typed completion and independent admission use the shared proof path exclusively. The retired single-claim completion basis is no longer accepted by the completion renderer, impact partitioner, or local completion reward exemption. Joint hypotheses are evaluated by `evidence_semantics/alternatives.py`; private frozen-set checks remain separate. Both source files are fingerprinted for reproducibility. No existing dataset is rewritten.

The Main production APIs `generate_turns()` and `build_canonical_episode()` expose no goal-policy or dispatch switch. Current production rejects a Scene without a typed Goal Plan before Main authoring. The batch generator now always calls `build_canonical_episode()`; there is no historical batch entrypoint or selectable episode builder. Journal, concurrency and restart regressions use current cited reports and typed-goal trajectories, with scripted language-review events only in infrastructure tests. Canonical reward replay now requires the current typed goal marker and semantics version; it has no historical reward fallback. The offline smoke and reward tests use the same current public policy. Intervention prefix validation uses the same current canonical builder and provenance admission as reward replay, rejecting missing or outdated semantic markers before candidate enumeration. Low-level historical `build_episode()` remains only for older single-episode regression fixtures. Its former alternate semantics-version selector is removed: current public-goal generation always uses the shared bounded proof, and the narrow legacy terminal patterns and prose helper are isolated in `inspection/historical_completion.py`. The current builder imports these helpers only on the historical fixture path. Existing serialized `public_goal_resolution` and semantics-version markers remain for replay compatibility; they are not production configuration options.

Production summaries retain `published_action_types` even without diagnostics. Unified audit independently counts actions by decision source. The batch acceptance report exposes scenario coverage for both goal-impact partitions and action counts for Canonical, goal-preserving and goal-disrupting rows; it rejects missing scenario families in either intervention partition and discrepancies between published and exported action distributions. A zero completion count within an intervention partition is visible but not an automatic failure (no artificial minimum ratio is imposed). Canonical must contain one complete action per accepted Scene. These are reviewed-row counts, not candidate capacity. Capacity/summary equality is retained as an integrity check, and journals remain intact.

Default publication does not materialize optional paired, local-review, visibility or event-timeline diagnostic projections in memory. The required `round_index.jsonl` remains: Unified Export uses its ordering to bind the candidate to the final signed journal. Required accepted claim-state and reward-state outputs and publication guards are unchanged. Enable diagnostics explicitly for engineering projections.

Shared Author/Critic clients retry a transient transport failure once with bounded backoff, preserving the same request (including Critic candidates). Canonical calls allow a 300-second request timeout. Invalid model JSON and semantic rejections still use content revision budgets. Completion authoring receives replayed public operand groups and all supported alternative operand sets; private frozen rows are not passed as evidence. A source-bound singleton entity terminal lookup may return an exact proper-name literal, without requiring JSON; private admission remains a separate veto.

### Decision-local public support certificates

The shared decision-context schema remains `maestro.evidence_semantics.v2`.
`maestro.public_support.v3` identifies the finer public support certificate.
Existing Task Plans, operator meanings, canonical reference waves, process
obligations and received reports are not rewritten by this analysis.

`evidence_semantics/support_trace.py` reuses the existing IR executor and records
cell dependencies for output values, filters, join compatibility, distinctness
and counts. Control dependencies include excluded records. A selected-row
lineage alone is insufficient to establish a complete count. The independent
private admission check preserves complete relation cardinality and matches all
required cells bijectively to frozen evidence. Unused values need not be true,
but required facts and completeness conditions still must be supported. Gold
only vetoes an already public derivation; it never fills a missing value.

`alternatives.py` rebinds exact typed Result/Summary alternatives, preserving
identifier spelling and record citations, and evaluates all joint combinations
within the existing hypothesis budget. Identity fields are evaluated by their
actual query effects. Results distinguish invariance, changed outputs, broken
explicit uniqueness requirements, and unsupported/unknown cases. Unsupported
terminal counterfactuals are not published as necessary recovery merely because
the current proof engine did not establish completion.

Explicit complete-row deliveries may retain null fields outside every output
and control dependency. Nulls remain null. A separate materialized-support route
may reuse an actual complete delivery of the same source-query contract and
unchanged parent dependencies. It does not arbitrate contradictory reports,
invent a delivery, or bypass a mandatory delivery obligation. The current scope
is bounded public IR, closed typed alternatives and equivalent queries; this is
not unrestricted source arbitration or general alternative-plan search.

`scenario/counterfactual_candidates.py` explores existing source-backed report
faults over separate record/value bindings, with at most 256 effect probes per
eligible terminal report. Ordinary legacy fault indices retain their behavior;
reserved indices extend the binding enumeration. Same-cell preserving and
sensitive variants are ranked together. Preflight effects are search hints;
actual public-witness, action, impact and reward replay still own admission.
Preflight pair counts are not counts of independently accepted opposite cases.

Generation, reward replay and Thinking consume the same support proof. Thinking
independently rebinds public reports and reruns both completion invariance and
recovery sensitivity. Completion language receives the actual supporting facts,
public predicates and unresolved alternatives. Its explicit output claims are
extracted clause by clause without showing the extractor the verified outputs,
then checked in code. Disputed input values must remain unresolved. Exact
attributed source quotations are not treated as newly authored conclusions.
Natural-language extraction and causal prose review remain model judgments;
failed or malformed reviews never become positive training examples.

For reproducible comparisons, keep the canonical bank immutable and use fresh
intervention output directories. Source fingerprints cover the new support and
language-validation modules; Thinking fingerprints include its support-engine
dependencies. Old cached Thinking and intervention journals must not be resumed
under a changed source signature. Production batches should regenerate derived
supervision with the current constructors. Capacity-only results are pre-review
potential, not published training positives.

Development regression artifacts for the frozen 43-scene comparison are under
`environment/data/dev_support_cone_v3/`. `baseline.json` records the input hashes,
`completed/` holds the final capacity census, and the replay/review summaries record
which checks actually passed. Intermediate experiments are retained separately.

Unified export qualifies Goal-preserving case IDs with `goal_preserving:` after independent bank replay. Candidate slots are bank-local because the two partitions may enumerate different perturbations at the same ordinal. The unified Case, decision/label foreign keys, claim snapshots and evidence-product joins use the qualified ID; stage decision IDs, source journals, prompts, reference actions and reward payloads remain unchanged. Goal-disrupting IDs retain their established form. Existing completed intervention banks can be re-exported without rerunning model generation.

Shared decision reward capture emits JSON-native snapshots before persistence and replay comparison. Runtime conflict-pair keys may remain tuples internally; nested arrays in persisted snapshots retain their original order and values. Strict equality against the final journal and published reward sidecar is unchanged. Already reviewed banks with serialization-only tuple/list drift can be re-exported without regenerating their reports or actions; fresh production must use the current source fingerprint.

Unified export uses `data_export/cases.py` for Case construction and journal collection in both partitions, and `source_io.py` for bank-local reward snapshot indexing. The partition verifier no longer imports the top-level exporter. Raw journal identity is retained until independent replay succeeds, then preserving foreign keys are qualified at the unified merge boundary. Serialized Case, Decision, reward and claim formats are unchanged.

### Independent intervention execution

The default runner executes preserving then disrupting to limit simultaneous
model load. Both commands read only the immutable Canonical bank. When model
services have capacity, execute the same two commands concurrently:

```bash
bash environment/run_batch.sh environment/data/pilots/production_parallel_50 50 250 250 --parallel-interventions
```

Each bank retains its YAML worker budget (currently 16) and model endpoint.
Parallel execution writes separate logs under `logs/` and waits for both banks
before Unified Export and strict acceptance. No preliminary opposite-bank
capacity screen is needed. Serial and parallel use the same selection rules;
external model review may still be nondeterministic. Capacity-only and
parallel review are mutually exclusive. Use a fresh root.

Cross-goal catalog comparison is offline only:

```bash
python -m environment.maintenance.audit_goal_contrast --batch-dir "$ROOT"
```


### Specialist execution boundary

The public IR evaluator is a verifier, not a Main Agent tool. A frozen
Macro with required professional tools must be dispatched and its result
received; a tool-bearing terminal may not be omitted merely because the
offline evaluator can derive its output. This applies to all six registered
O1 tools. Tool-free terminal reasoning retains the existing bounded public
support policy. The compiler's nontrivial calculation classification remains
the source of ExecuteCodeAction requirements; no artificial tool quota or
extra user-facing process requirement is injected. Specialist terminal
Results use exact cited records; review and public/private admission remain
separate. The capability-policy version and generation fingerprints change;
use a fresh batch, not an old canonical prefix or incomplete journal.

Batch acceptance compares the planned and actual canonical tool assignment
multisets per Scene, including zero-count tool classes. Intervention summaries
separate eligible and initially selected tool-bearing decisions from actual
reviewed published actions. Missing coverage in an intervention partition is
diagnostic, not a reason to manufacture a task or relabel an anomaly.

### Canonical anchor preservation

Intervention candidates with a current witness-bound nonblocking proof and an
admissible clean delegation keep that task batch before dynamic scheduling.
Current requests and assignment contexts are rebuilt; the same task, operation,
tool, model and acquisition route must bind again. Required repairs, unresolved
conflicts and unsupported witnesses do not use this route. Final reviewed
feedback and Main actions are still replayed and partition-checked. Both banks
use the same policy, not a target-label-specific dispatch override.

`execution_coverage.canonical_anchor_by_tool` reports initial/later clean
decision counts, simulated and eligible rounds/trials, preserving yield,
screening outcomes and anchor admission reasons in normal and capacity-only
summaries. No per-tool quota is imposed. Existing Canonical data are reusable;
new intervention output directories are required for the changed code signature.

### Source-scoped relational evidence

The typed context inventory is derived from the actual source schema's
identity roles (case, project, event, entity position, final entity and
observation), rather than a fixed source-name allowlist. Complete profiles
are materialized on actual source records, including distractors, independent
of target eligibility. Same-subject relations bind only distinct-origin
records connected by real producer/consumer dependencies. These supplemental
operational annotations are synthetic, not additional YAGO facts.
Only selected, directly acquired records enter the bounded public report
(maximum four per Macro); the executable relation and provenance are
unchanged. Existing public witness, field-lineage, action-binding and final
review checks still decide the impact of an intervention. No tool or
goal-partition quota is added.

Fresh variable-size task plans also rotate complete discovery source
profiles independently of their already-frozen browse/keyed dependency
structure. This allows a real keyed image acquisition in a later wave
without adding fake prerequisites or execution rounds.

The context inventory and source binding have changed: generate new
Task Construction and Canonical data in a fresh root. Existing frozen
scenes and reports must not be silently reinterpreted under the new policy.
