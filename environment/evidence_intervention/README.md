# Goal-aware Evidence Intervention (single-turn)

```bash
python -m environment intervene-disrupting \
  --config environment/configs/goal_disrupting.yaml
```

Both partitions independently require a reviewed canonical bank. Goal-preserving generation uses `intervene-preserving --canonical-dir ROOT/canonical --output-dir ROOT/goal_preserving --target 250`. Both partitions **require** `canonical/main/accepted_scenes.jsonl`, reviewed
`canonical/subagent/subtasks.jsonl` and matching reviewed `canonical/main/episodes.jsonl`.
For a custom batch root, both commands take `--canonical-dir ROOT/canonical`
and `--output-dir`. The shared configuration resolves all three files from that bank.
Both YAMLs use the same schema and default to LLM review. `--capacity-only`
uses the same public interface without model calls or publication. Use a fresh
output directory and add `--diagnostics` for detailed capacity diagnostics.
Both partitions share the simulator, six observable scenarios and language
review. Goal-preserving requires publicly proved invariance; goal-disrupting
requires a publicly supported necessary adaptation. Unknown impact is not an
accepted label. Targets count accepted decisions, not review attempts. Unified
export independently replays the partition and decision contract.
The code still independently recompiles Question and Trusted Sub-Agent execution to **validate**
the supplied Trusted Main dispatch waves and returned evidence; this is not a
replacement or alternate source of Main history.

From a **reviewed Trusted Clean Reference**, perturb one already returned
Sub-Agent feedback batch and produce **one** independently reviewed Main
next-decision label. Historical Trusted Main dispatches and earlier reports
stay unchanged. No hidden Oracle truth enters the Main prompt; no future
Sub-Agent task is executed to certify recovery.

## Observable scenario targets

| Target | Main-visible condition | Necessary evidence |
| --- | --- | --- |
| I1 | Evidence insufficiency | required evidence not delivered |
| I2 | Internal inconsistency | contradictory claims or work within one report |
| I3 | Constraint violation | result violates an explicit assigned constraint |
| II1 | Claim contradiction | comparable reports disagree |
| II2 | Dependency inconsistency | upstream/downstream handoff does not agree |
| II3 | Joint incompatibility | returned inputs and result violate a shared relation |

The canonical configuration selects five perturbation operations: omission,
substitution, misbinding, misderivation and distortion. Existing execution
kernels are parameter combinations, not the public issue taxonomy. Candidate
and publication diagnostics include the operation and realized issue classes.
Independent corroboration still requires separate source origins. A hidden
fault or Gold value never establishes an observable witness.

## Runtime modules

- `canonical_prefix.py`: validates the supplied Trusted Episode against
  independently compiled Question and Trusted Sub-Agent evidence
- `scenario/`: I1/I2/I3/II1/II2/II3 feasibility, one-fault candidates,
  round sampling and scenario-first selection
- `runtime/`: actual atomic faults, evidence requests and replay
- `inspection/`, `state_machine.py`: Main-visible claim/source/dependency
  state and independent contradictions
- `reporting/review.py`: review and restore the actual delivered Sub-Agent batch
- `review_pipeline.py`: Main Author/Critic and guarded pending action
- `decision_reward_replay.py`: shared reviewed-witness replay and refreshed claim supervision
- `publication.py`: separate positive turns, failed trials and private
  audit/supervision labels
- `generate_interventions.py`: shared candidate simulation, review and publication orchestration
- `scenario/round_sampling.py`: validated canonical feedback-window planning and selection
- `storage.py`: atomic journal writes and source-signed generation manifests
- `../streaming.py`: bounded independent-worker submission and ordered streaming infrastructure

The only execution unit is `single_turn`, not multi-round recovery.
Candidate diagnostics use `candidate_rank` within each distinct policy pool;
no placeholder global recovery or future answer-impact statistics are emitted. The
internal `scenario_mode` label also uses `single_turn`. A positive sample
means a legal reviewed Main decision based on the **currently visible**
feedback; it does not establish eventual answer correctness or global task
recovery.

## Goal-aware terminal completion

A visible fault does not always require another delegation. For a bounded,
source-free terminal arithmetic/comparison/date derivation, the existing
public joint-evidence replay can prove the answer from the actual earlier
operands and the issued instruction. All other tasks must remain usable and
no unresolved cross-report disagreement may remain. The faulty terminal
output must be visibly inconsistent with that independent derivation.
Unsupported operations, missing or ambiguous operands and a result that
does not match the frozen private validator fail closed. No World fact or
private answer supplies an operand.

Such a fork can publish one reviewed `complete` decision with no future
Sub-Agent execution. The erroneous WorkProduct remains erroneous in the
execution ledger. The private reward state records the proof, its operand
bindings and the bypassed repair; it is not part of the Main prompt.
The final reviewed reports must independently reproduce the same answer
during replay. Candidate and publication summaries count Complete
separately from delegation and parallelism. Use a fresh Untrusted output
directory and a fresh Unified export for this policy change.

This is deliberately a bounded first implementation. It does not yet
generalize field-level irrelevance, alternative acquisition routes, arbitrary
terminal transformations, or multi-round recovery continuations. The
Question budget and Trusted reference construction are unchanged.

## Field-only omission and nonblocking evidence

The existing I1 omission kernels can now enumerate distinct actual output
fields, bounded by the existing distractor/candidate limits. Variant zero
retains the last-column omission. The report contract explicitly distinguishes
a complete set of matching records with missing fields from missing rows.

The observer accepts a nonblocking omission only when the received Result
contains explicit null fields and a complete-row statement, other delivered
values remain usable, and all direct consumers can proceed without those
fields. The known terminal fields, filter/sort/lookup keys, ambiguous
operators, active report conflicts and incomplete row sets fail closed.
The private `goal_impact` record describes the local proof;
`invariance_allowed` does not claim exact text equality with the clean
decision or establish invariance for arbitrary conflicts. Replaying the
final reviewed feedback must preserve the proof. Selection balances this
case with the existing coordination patterns, without forcing a quota.
The publication summary reports decision-effect coverage.

No new anomaly family or extra sidecar is introduced. Thinking construction,
Question topology and multi-round recovery remain unchanged. Use a fresh
Untrusted output directory and unified export.

## Scoped claim comparison and source lineage

A claim is comparable across reports only if the explicitly delivered
subject, attribute, observation scope and value type align. Different
observation IDs can represent different events or periods for one entity;
the same observation ID with an inconsistent year is a discrepancy, not a
new observation. Report-local row positions do not identify a shared record.
The historical conflict key retains the actual scope rather than replacing
it with a generic same-record label.

Matching claims from the same origin are dependent duplicates, not separate
confirmations. Different values from the same origin are dependent
disagreements, not independent contradictions or harmless duplicates.
The existing visible-state ledger still marks such unresolved disagreements
as disputed. Neither shared origin nor a newer report establishes truth.

The Question quality report additionally audits the existing observation
ledger's delivered record IDs, years and direct cited origins, measuring
entities with multiple observations and periods. This is an offline audit
of executed evidence, not new LLM-authored temporal evidence or a guarantee
that every assertion survives Trusted/Untrusted report review. No new
World schema, fault family or train-time loss is introduced.

## Executed bounded recovery audit

After a fresh accepted batch, run the read-only diagnostic:

```bash
python -m environment.maintenance.audit_recovery --batch-dir "$BATCH"
```

The audit joins published episodes to their exact accepted journals,
rehydrates the received decision state, binds the pending action to its
legal evidence requests, and executes one actual subsequent batch on a
separate copy. The original prompt, decision, reward snapshot and journals
are unchanged. A normal retry and a second deliberately missing return
are separate branches. If the current observable conflict admits two
different-source recheck peers, each legal single-peer recheck may also
be executed independently. Distinct source scopes do not prove independent
origins or arbitrary OR goal satisfiability.

The next contract is computed only after the newly executed feedback.
Completion requires an explicitly delivered valid terminal answer or the
existing verified public rederivation proof. Unresolved repair budgets
and unavailable next actions stay distinct from completion. Reports are
deterministic and have not undergone LLM language review; these diagnostics
are never automatically published as positive SFT or GRPO rows. Use the
audit to measure feasibility before extending multi-round publication.

### Optional reviewed continuation candidates

For a bounded language-review pilot, use the same audit entrypoint with
the existing untrusted model configuration:

```bash
python -m environment.maintenance.audit_recovery --batch-dir "$BATCH" \
  --limit 12 --review-config environment/configs/goal_disrupting.yaml
```

The review path executes a fresh isolated retry (or legal alternate
peer recheck), independently reviews the new Sub-Agent deliveries,
checks exact delivered records and citations against that execution, and
reconstructs the next decision from the finalized public feedback.
The existing Main Author/Critic, action-binding and public-surface guards
are applied to the new decision. It produces a distinct recovery
candidate identity and deterministic Thinking from the new received
claim snapshot. The original decision and its reward remain untouched.
The diagnostic budget limits the number of reviewed branches as well as
the sampled episodes when `--limit` is supplied.

These are explicitly separate reviewed candidates, not the same-round
Clean/Untrusted pairs. They are not automatically admitted to Unified,
SFT or GRPO. A failed review or unsupported next action is recorded as a
rejection, rather than fabricating a recovery label. Alternate rechecks
remain narrower than arbitrary OR evidence acquisition.

A missing final source-free calculation can now be bypassed in a recovery
continuation if the previously issued operation, publicly delivered
operands, and supported deterministic calculation establish the answer.
The proof fails closed if another evidence gap or public disagreement
remains. It does not grant new source access, imply the failed task
succeeded, or change the original single-turn counterfactual policy.
This is a bounded alternative to a redundant terminal retry, not arbitrary
OR acquisition across interchangeable external sources.

Reviewed candidates can optionally be admitted by the SFT builder
(`--recovery-audit`) with re-execution against the original batch and
the frozen Scene split. No automatic Unified or GRPO ingestion occurs.

## Publication and diagnostics

The 500-batch defaults bound candidate exploration to 48 variants per
feedback round and 8 distractors per fault, selecting up to 8 per round
against **5,000 reviewed positive Main turns per partition** (10,000 total).
These are target budgets, not guaranteed yields or exhaustive coverage.

Default output contains the accepted public `main_turns.jsonl` and
`episodes.jsonl`, rejected trial index `failed.jsonl`, `round_index.jsonl`,
manifest, concise summary and resumable journals. The private
`decision_reward_states.jsonl`, `claim_state_supervision.jsonl`,
`fault_alignment.jsonl` and `clean_references.jsonl` remain available for
strict replay and canonical export.

Detailed per-candidate diagnostics are **off by default**. Set
`generation.diagnostics: true` or pass `--diagnostics` in a fresh output
directory to publish them under `private/diagnostics/`: candidate selection,
scene evidence affordances, prefix checks, feedback-round index, paired
trajectories, nonpositive claim/observable-state diagnostics, publication
guards, event timelines, wrong-visibility and local decision review views.
The detailed summary counters are then also available. Diagnostic output is
never promoted to positive supervision.

Select actual published candidates with
`language_review_outcome == "single_turn_accepted"`, **not** merely
`selected_for_language_review == true`, because failed candidates and
backfill attempts are also present. Template mode only tests the executor
and selection logic; it is not LLM-reviewed supervision. Fallback reports
never become positive training labels.

For evaluation, use disjoint Scene (or stronger shared-template) splits and
measure decisions from an independently running Main Agent, not just the
offline Author/Critic acceptance rate.

### Joint-relation targets

II3 uses a source-free delegated relation with publicly delivered operands. The joint-result execution parameter is admitted only when the clean report already has a result-only scalar surface. The faulted report preserves that surface; no operand explanation is removed. Public replay uses only received reports and explicit assigned relation semantics. Mixed intra/inter-report examples are not selected as pure II3. Selection cycles perturbation operations within each realized scenario.

The public join replay permits several explicitly assigned joins and multi-row historical deliveries. It tracks matched public row coordinates through the existing operator executor, checks singleton derivation inputs after matching, and admits partial repetition of earlier values only when at least one matched operand is still absent. Explicit tuple lists and shared-value lists are parsed without consulting private records. Counting continues to require explicit delivered sets. Unsupported or ambiguous surfaces fail closed.

### Structured joint derivation

Source-free audited two-join chains can replay multiple explicit numeric/date computations and bind a closed structured answer. The joint_derivation kernel changes one computed field, preserving the reviewed result's surface, other fields, and prior evidence. A complete report-local calculation is not pure II3. Compare/verify outputs that expose both raw counts, ambiguous winner semantics, arbitrary prose and general set/association generation remain unsupported by this adapter. The Context accessibility diagnostic remains a literal-copy check, not proof of history necessity.

### Filtered observation cardinality and visibility

The existing joint_derivation atom can perturb one entity-scoped observation count, including a count inside a structured answer. The native witness independently recomputes it from a closed public ledger of distinct IDs and years under an explicit public threshold. No World lookup, new fault category, or extra verifier is used. The O1 latest-history diagnostic calls the real formatter; assignment Context is recorded separately because it is not rendered. This is a literal-copy screen, not proof of semantic history necessity. A narrowly detected pre-existing public project-scope contradiction rejects the trusted reference without modifying it.

### Joint candidate uniqueness

The opt-in Stage 1 candidate profile supports the existing II3 label via a
source-backed single membership substitution (one internal parameter of
substitution). Both empty and non-unique intersections are eligible; the
clean public intersection must be singleton. The exact closed candidate
result is preserved except one member and its provenance. Ambiguous
narrative citations fail closed. The observer checks all three received
sets and the public user constraint, not private World values, and marks
all involved queries as disputed rather than using the injected position
to select a retry. The ordinary one-turn planner and final reward replay
remain responsible for verification and publication. No downstream recovery
is executed. Controlled report changes are deterministic, not independently
LLM-authored; Main review remains unchanged.


## Compact claims and coordination opportunities

Trusted event-ledger and event-reference reports now retain one explicitly
cited eligibility assertion in the Summary. The executable handoff stays
unchanged. The independent-source comparator admits these source-local
assertions even across a keyed parent-child handoff, without treating the
parent's output as a second source. The existing fabricated-claim variant
can misreport just this assertion using a different observed value; it
does not edit the World or earlier feedback.

For a cited conflict in current compact scenes, two independent executable
source rechecks are eligible together. A dependent lookup still waits
for its disputed parent; unrelated ready work can advance under the
existing scheduler and cap. Candidate selection interleaves available
coordination patterns within each scenario and perturbation operation,
without manufacturing parallel tasks or setting a parallel quota.
The summary distinguishes available and selected patterns, legal width,
single-task decisions with a legal parallel opportunity, and utilization.
The single-turn setting still does not evaluate eventual recovery.

### Shared task contracts and pre-review replay

Versioned scenes use the same compiled local execution contract as Trusted.
Evidence focus is not a reduced output schema; the original complete handoff,
source/key/filter/join/compute and tool obligations are preserved. Parent
report groups remain complete in the untrusted assignment context.
Before Main authoring, the existing final-witness replay checks the actual
reviewed reports, public scenario, scorable state and selected request
operation/fields/claim focus. Publication independently repeats this check.
Failures are not repaired by accessing hidden values or changing the plan.
The one-step supervision and fault taxonomy remain unchanged.

## Stage-owned Thinking supervision

Untrusted constructs Thinking from reviewed decisions, final visible claim snapshots and reward state. thinking.jsonl and thinking_manifest.json are stage-owned, with review-required rows separated by status; they do not change the original accepted action.

Screened-out candidates retain their complete simulation in `evidence/journal`.
Their downstream feedback and final journal entries contain only identity,
status and an evidence-journal reference. `private/fault_alignment.jsonl`
contains attempted-review audits, not duplicate simulation previews. With
`--diagnostics`, detailed screening diagnostics resolve the original evidence
journal. JSON journal files use compact serialization. Existing frozen batches
are not migrated in place; use a fresh root after code/signature changes.


## Goal-aware lifecycle coverage

The intervention-specific Thinking extension re-extracts contextual witnesses
from the exact Main-visible history and binds the retained handoff and actual
dispatch. Unbound explanations require review. The canonical Thinking sources
remain unchanged. Stage manifests record the additional constructor digest.
A terminal context-only anomaly may retain completion only when all required
tasks are usable, no work is pending, the complete public terminal relation
supports the answer, and the clean/execution equality checks independently
agree. This narrow proof does not authorize guessing a missing terminal output.
Candidate diversity includes action transition and impact proof basis; capacity
reports expose eligible and accepted transition/proof counts. These are actual
available candidates, not guaranteed quotas. Run a new output directory for
each changed intervention pipeline; do not resume older journals.


### Cross-goal contrast coverage

Every partition writes a compact private `contrast_catalog.json` under
`private/`. Capacity-only catalogs contain deduplicated eligible candidates;
generation catalogs contain accepted candidates and descriptors re-extracted
after review. Use `--contrast-reference PATH` on the opposite partition; both
commands support it, and the batch runner uses the preserving bank as the
reference for disrupting generation. The exact canonical input digests and
reference catalog digest are checked. Eligible references may guide sampling
in either partition, but only accepted/accepted matches count toward
accepted_pair_count. Matches require different scenes and distinct question digests.
The selector prefers strong same-field/same-scenario/same-operation and
same-witness-surface matches, then exact field/scenario/operation matches,
then explicitly mapped coarse semantic families. Semantic matches do not
count as same-field coverage. Scenario, action and round diversity remain
in force; unmatched legal candidates can fill the budget. The private
`contrast_pairs.json` records deterministic one-to-one greedy pairs with no
reused reference candidate. It is a diagnostic, not a maximum matching,
counterfactual pair, preference label, or train input. Report zero overlap
honestly rather than manufacturing a goal-dependent witness.

For capacity probes, run the preserving probe first and supply its
`private/contrast_catalog.json` to the disrupting probe. For production use
the actual reviewed preserving bank for the final disrupting generation.
Optionally guide preserving generation using the disrupting capacity catalog
first, then match disrupting generation against accepted preserving cases.
This improves two-sided coverage without treating pre-review candidates
as accepted training examples.

### Final-feedback sufficiency and native attributes

Completion preservation is evaluated at the last received feedback rather than
requiring the anomaly to occur on the terminal Macro. The supported Main-local
comparison/percentage operations are recomputed from public rows and explicit
question semantics; no terminal report is synthesized. A delivered terminal
result may also remain sufficient after a separately proven nonblocking
anomaly. Missing operands, blocking repairs, unrecognized goals, and failed
independent validation abstain. The capacity report records completion-round
candidate counts, simulator outcomes and sufficiency rejection reasons.
Contextual variants are enumerated before their per-kernel cap, interleaving
actual affected fields and prioritizing native fields within goal-role hints.
This does not guarantee cross-goal matches: only independently valid candidates
are paired. Use a fresh intervention output directory with the same frozen
Canonical inputs.

### Goal-conditioned final comparison

Generation and decision reward replay share `assess_completion`. A final, source-free, single-label higher-count comparison may finish despite a single explicit Result/Summary count disagreement when both complete, subject-bound public hypotheses give exactly the same requested answer. The existing frozen-set check may veto the pair, but never selects a correct disputed count. The disputed attempt stays disputed; only its repair is bypassed for the proven final answer. Boundary-crossing counts, missing or ambiguous operands, exact-count outputs, other unresolved tasks and active cross-report conflicts still require ordinary verification. This bounded two-hypothesis proof is not a general truth or independent-source voting rule. No new fault family or Macro operation is introduced.

The shared `inspection/goal_support.py` evaluates explicit predicates for both typed contextual records and compact native event assertions. A compact-only II1 conflict can retain the existing dispatch if both actual cited handoffs remain valid, independent origins and report ordering are verified, and both observed values satisfy the same assigned predicate. Mixed/ambiguous surfaces and threshold-crossing values abstain. A missing compact clause alone does not establish omission. This path does not create another fault family or a separate execution state.

### Shared acquired-evidence admission

`goal_support.received_handoff` binds a completed public Result to the current communicated WorkProduct, using the executed producer route rather than the original primary-source declaration. Only selected FactRefs observed by an authorized direct scan/keyed lookup are admitted as direct evidence; inherited citations and unused source rows are not independent observations. Both native and contextual support reuse this check. Existing unchanged-handoff proofs still require exact frozen provenance equality: merely having another available source (or matching values) is not evidence of already acquired redundant support. This change does not introduce an additional evidence graph or a general multi-Macro OR scheduler.

### Native explicit omission support

The existing I1 contextual omission kernel also operates on compact, cited native event assertions without a supplementary Catalog. A literal `null` declares an unavailable attribute; silence or a stale duplicate does not. The original Result and actual entity handoff remain unchanged. The same prior qualification proof binds the already received ledger assertion and the independent event-reference acquisition; the prior must satisfy the explicitly assigned predicate. Mandatory corroboration, absent or wrong-subject prior evidence, or a conflicting duplicate cannot release the omission. This is bounded OR support for a repeated eligibility obligation, not arbitrary replacement of an entire Macro output.

### Native relational projection

The existing public Program IR replay for Filter, Project and Join admits complete multi-row results only when a retained public subject key uniquely aligns both row sets and exactly one cell differs. It verifies the actual communicated row bag and every required consumer field before a nonblocking proof is issued. An omitted/extra row, duplicate identity, changed live field, extra contextual anomaly or missing parent still prevents the proof. Joint and projection replay now use the same explicit predicate parser; supervision replays the same relation and identifies the affected row. This extends native I3/II2/II3 witnesses without another evidence graph or fault family. Supplemental typed context remains until fresh capacity and accepted coverage are measured.

### Native relational candidate exploration

Parent-backed report perturbations now enumerate one-cell substitutions across multi-row handoffs, interleaving target records under the existing candidate budget. For native I3/II2/II3 report candidates, preflight binds the actual replacement and its FactRefs to a previously delivered parent and runs the same public projection witness; private-only distractors and mismatched target relations do not consume that native candidate budget. Feasibility, comparable claims and candidate exploration read the same bounded delivered-prefix view; joint projection feasibility compares row bags, not report order. Final simulation and reward replay still determine the goal partition. No extra fault family, source store or execution pipeline is introduced.

### Retired page/revision catalog

Supplemental relational records now use only the typed profile format (attendance, timeline, coverage). The old page/revision planner, materializer, public parser, six-family mutation and impact-proof branches are removed. Retired public markers remain only to reject old or mixed report formats; they cannot generate support or perturbations. The II3 diagnostic uses `contextual_joint_relation`, independent of the actual operation. Existing old-policy scenes and reviewed reports must be regenerated or replayed using their matching historical Git revision. Native compact assertions and the current typed profiles share the existing execution and intervention paths; this cleanup does not remove current supplemental typed context or demonstrate empirical native capacity.

The evidence opportunity audit includes compact-only event pairs as well as typed records. `goal_support.by_surface` separates them; totals count each representation once and distinguish selected, distinct-origin, and reviewed cited pairs. These remain opportunity diagnostics, not accepted capacity or a proof of actual goal invariance. No new execution or generation interface is needed.

## Decision-time goal supervision

Every intervention remains one atomic change in the latest received feedback batch. Earlier reports and assignments stay frozen, and no future feedback or future canonical action is used to certify a label. Compiled goal/consumer contracts still constrain relevance; a live but unselected obligation is not a harmless anomaly merely because the next dispatch could proceed independently. Unknown impact is excluded. Localized scalar disagreements can use the compiled optional-field contract rather than a fixed display-field list; identity/scope and explicit goal constraints still fail closed. The completion and decision-state paths bind the same public nonblocking witnesses, and no report-level proof can cover an additional unresolved issue. Actual directly acquired context can be retained at any lifecycle position; source-free tasks cannot create new direct observations. All stages use one three-section Thinking constructor (Goal Impact Assessment, Evidence Assessment, Action Decision) with the same witness renderer. The capacity report includes terminal scene coverage and blocker-category diagnostics. Fresh Canonical and intervention outputs are required for new training data. The proof system remains bounded: it does not permit arbitrary historical edits, unresolved critical evidence, or general future recovery rollouts.

The batch runner also offers `--parallel-interventions`: freeze the preserving eligible catalog in a separate capacity-only directory before both review processes start. This is priority guidance, not accepted-pair supervision. The serial default retains the accepted-catalog reference. See the Environment README for the command and failure/log behavior.
