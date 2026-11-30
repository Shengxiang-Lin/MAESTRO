## Frozen private Global Judge context

The canonical exporter now freezes private evaluator inputs alongside
the unchanged method-independent Main decision dataset:

```text
environment/data/unified/
  cases.jsonl
  decisions.jsonl
  private/
    decision_labels.jsonl
    scenes.jsonl                     # private Stage1 World + Macro Graph
    claim_state_supervision.jsonl   # published Stage4 pre-action claims
```

The private files are SHA256-bound to `manifest.json.private_context`.
They are **evaluator-only**: the O1 policy prompts remain unchanged;
no World, gold answer or unseen claims are inserted into a Main prompt.
Only claim snapshots for published Stage4 decision rounds are retained.
Claims from the current/future round are rejected.

The exporter requires matching reviewed Trusted Sub-Agent reports and complete published pre-action claim snapshots. Re-export old datasets from their matching generation inputs rather than attaching sidecars separately.

Run `python -m environment.data_export.audit --output-dir
environment/data/unified --verify-manifest` to verify all hashed files.

---

# MAESTRO method-agnostic unified data export

The generation workflow is now Question → Trusted → Untrusted, with inputs
under `trusted/{subagent,main}/` and `untrusted/`. Stable historical internal `stage3`/`stage4` IDs and pair-field identifiers
are unchanged; exported view filenames use functional names.

## Clean / faulty Stage-3/4 paired decisions

The exporter keeps the existing canonical `cases.jsonl` and
`decisions.jsonl` **unchanged as input interfaces** for `baseline/da-sft`
and `baseline/da-grpo`. It additionally exposes *non-prompt metadata*:

- `stage: "stage3" | "stage4"` and
  `trust_label: "trusted" | "untrusted"` on each decision
- `pair_group_id` on BOTH decisions for the same original Scene and
  decision round
- `paired_clean_case_id`, `paired_clean_decision_id`, and
  `clean_reference_id` on Stage-4 decisions
- an explicit `views/decision_pairs.jsonl` Stage4-to-Stage3 mapping
- directly usable `views/trusted_decisions.jsonl` and
  `views/untrusted_decisions.jsonl` for separate sampling/training

**These fields are exporter metadata, not text added to Main prompts.**
The existing `source: "clean" | "untrusted"` and Case
`kind: "clean" | "fault_injected"` remain supported. The exporter
includes only **accepted** Stage-4 decisions in decision/pair views;
diagnostic or unreviewed fault Cases may still be retained in
`cases.jsonl` for private analysis.

One-command export for the maintained 500-candidate batch:

```bash
python -m environment.data_export \
  --batch-dir environment/data/batches/final_500_2000
python -m environment.data_export.audit \
  --output-dir environment/data/batches/final_500_2000/unified \
  --verify-manifest
```

Produced files:

```text
final_500_2000/unified/
  manifest.json
  quality_report.json
  cases.jsonl                         # all clean and reviewed fault Cases
  decisions.jsonl                     # Stage3+Stage4, trust-tagged
  views/
    trusted_decisions.jsonl            # trusted only
    untrusted_decisions.jsonl            # untrusted feedback, correct teacher action
    decision_pairs.jsonl              # same-Scene, same-round counterfactual links
  private/
    decision_labels.jsonl             # evaluator-only expert and reward state
    scenes.jsonl
    claim_state_supervision.jsonl
```

An example pair index record (abbreviated):

```json
{
  "scene_id": "scene-001",
  "decision_round": 3,
  "clean_reference_id": "clean-...",
  "stage3_case_id": "clean:scene-001",
  "stage3_decision_id": "stage3:scene-001-round-03",
  "stage4_case_id": "scene-001-fork-round-03-candidate-002",
  "stage4_decision_id": "stage4:scene-001-fork-round-03-candidate-002:round:03",
  "pair_type": "same_scene_round_clean_vs_faulty_feedback",
  "prompt_changed": true,
  "reference_action_changed": true,
  "preference_label": null
}
```

A Stage-4 row **must** match a published Stage-3 decision at the
same `scene_id`, `decision_round` and `clean_reference_id`; missing,
cross-Scene or different-round links fail closed. Many fault candidates
may pair to the same Stage-3 decision.

These are *counterfactual contexts*, **not** preference-ranking pairs.
The Stage-3 action is correct for trustworthy feedback and the Stage-4
teacher action is correct for the fault-conditioned feedback. Do not
automatically treat the Stage-3 action as "chosen" and the Stage-4
action as "rejected", or vice versa. For contrastive training, first
specify a learning objective that compares the two *contexts* and
their separately appropriate actions. All train/test splits must group
by original Scene (or a stricter shared-source template), keeping the
entire pair and all fault variants in the same split.

The Trusted Main accepted-scene publication can be a **subset** of the original
Stage-1 Scene bank. The exporter validates the Stage-4 manifest against
`trusted/main/accepted_scenes.jsonl` when present, while preserving compatibility
with older Stage-3 exports that only provide the original Stage-1 input.
All three new view hashes are recorded in `manifest.json` and checked by
`--verify-manifest`.


`python -m environment.data_export` exports only **base evidence and
Main-Agent decisions**. It does not pick a training/evaluation split, choose
loss/reward labels, filter generation modes, or write any trainer-specific
Parquet. These are responsibilities of the individual `baseline/*` methods.

## Input

Use the matching accepted Stage-1 Scenes, Stage-3 clean episodes and Main
turns, and Stage-4 publication output. The exporter checks both generation
manifests, clean-reference IDs, accepted single-turn Stage-4 publication state,
case identity and exact Orchestra-o1 Main prompt reconstruction.

```bash
python -m environment.data_export \
  --scenes environment/data/batches/final_500_2000/question/questions/scenes.jsonl \
  --clean-episodes environment/data/batches/final_500_2000/trusted/main/episodes.jsonl \
  --clean-turns environment/data/batches/final_500_2000/trusted/main/main_turns.jsonl \
  --untrusted-dir environment/data/batches/final_500_2000/untrusted \
  --trusted-reports environment/data/batches/final_500_2000/trusted/subagent/subtasks.jsonl \
  --output-dir environment/data/batches/final_500_2000/unified
```

Or use the shorter `--batch-dir` command above. If rerunning an existing
export, supply `--overwrite` explicitly or choose a new output directory.

## Output (no method-specific datasets)

```text
environment/data/unified/
  manifest.json
  quality_report.json
  cases.jsonl
  decisions.jsonl
  views/
    trusted_decisions.jsonl
    untrusted_decisions.jsonl
    decision_pairs.jsonl
  private/
    decision_labels.jsonl
```

- `cases.jsonl`: one clean Case per accepted Scene plus reviewed Stage-4
  fault Cases. Includes private frozen-reference and one-step fault provenance;
  unobserved/rejected cases never supply positive Main decisions.
- `decisions.jsonl`: one **accepted/published Main decision** per row, with
  unique `decision_id`, `scene_id`, `case_id`,
  `generation_mode`, exact `prompt` (a single O1 user message),
  `visible_state.subtask_history`, and complete `reference_action`
  (`action`, `reasoning`, `params`). Stage-3 decisions appear once;
  Stage-4 distinct fault candidates are keyed by
  `(round_sample_id, decision_round)`.
- `private/decision_labels.jsonl`: offline `ground_truth`,
  `reference_action`, and optional Stage-4 reward state, keyed by
  `decision_id`. **Never expose this object to a policy prompt.**
- `quality_report.json`: structural integrity, sources, actions, generation
  modes, duplicate/conflicting prompts, per-Scene imbalance and fault kinds.
- `manifest.json`: frozen input/output hashes and counts. Baselines
  validate base-file hashes before transforming data.

The base export retains all accepted next-step Main decisions, including
explicitly labeled template modes. Method-specific label eligibility
is decided downstream; rejected and unobservable 4A candidates are never
silently converted into positive decisions.

Check a persisted base dataset:

```bash
python -m environment.data_export.audit \
  --output-dir environment/data/unified --verify-manifest
```

The base layer deliberately has **no** `splits.json`, `train.parquet`,
`eval.parquet`, `adapters/da-sft`, or `adapters/da-grpo`.

## Method-owned conversion

```bash
python baseline/da-sft/prepare_data.py \
  --source-dir environment/data/unified \
  --output-dir baseline/da-sft/data
python baseline/da-grpo/prepare_data.py \
  --source-dir environment/data/unified \
  --output-dir baseline/da-grpo/data
```

Each baseline independently defines its example format, reviewed-label
policy, Scene-group train/val/test selection, quality checks and storage.
Both start from the same deterministic `seed=17` split algorithm for fair
default comparisons, but each writes its **own** `data/splits.json`.
Use `--split-map baseline/da-sft/data/splits.json` on DA-GRPO (or vice
versa) to pin exactly the same assignments. Existing MAESTRO risk exports
can also accept that file via their `--split-map` flag.

Train/eval/test split is **by Scene**, never by decision, branch or fault
variant. A Scene's clean and untrusted decisions cannot cross splits.

The two data preparation scripts write their *own* `quality_report.json`.
They omit unreviewed/fallback actions by default, report duplicate/conflicting
labels without auto-deletion and reject identical prompts shared across
different splits. `--strict-conflicts` additionally rejects conflicting
expert actions for the same prompt.

Data preparation now shows phase-specific `tqdm` bars with counts, throughput
and ETA; completed Case/decision conversion stages also show useful
acceptance or action statistics. Use `--no-progress` on the `python -m environment.data_export`
command to suppress progress bars when running CI or redirecting logs.
This changes only the display, not the generated records or split policy.


## Single-turn publication semantics

Current Stage 4 writes one reviewed Main next-decision per selected candidate,
using journal status `single_turn_accepted`. The current runtime and exporter
do not accept old `recovered` episodes as new input. New Stage-4 Cases set
`recovery.decision_accepted=true` and `recovery.globally_recovered=null`:
there is no future Sub-Agent execution to evaluate. Existing archived unified
datasets remain unchanged on disk; regenerate new data with this single-turn
schema and a fresh output directory.
Dataset preparation should use `decision_accepted` when testing publication
eligibility rather than treating null global recovery as failure.

## Private evidence products

Every canonical export freezes `private/trusted_evidence.jsonl` (reviewed typed WorkProducts) and `private/untrusted_evidence.jsonl` (the affected published attempt only). These are not policy inputs. The manifest binds both sidecars, and export validates source hashes, clean references, public returns and exact published branch journals. Explicit input exports must supply `--trusted-reports`.

## Shared Trusted / Untrusted decision rewards

The canonical exporter deterministically replays each accepted Trusted history from its reviewed Sub-Agent reports, capturing all legal ready goals before each action, including verified Main-local completion. It also freezes Trusted visible claim snapshots for every decision after round one. Untrusted reward snapshots continue to come from the final feedback replay. Both use the same private reward state schema and scoring function. Trusted has no explicit batch cap; its current dependency-ready goals define the feasible width. Untrusted retains its configured parallel cap. Public prompts, reference actions, and existing case/decision identities are unchanged. The manifest reports `decision_reward_states_by_source` and missing-state counts across both sources. Re-export an existing matching batch into a new directory; no LLM regeneration is needed. All MAESTRO reward modes can use both sources with valid states.

For the final batch, verify `accepted_fault_cases == paired_decisions == 2000` before training. Accepted fault Cases include the entire clean episode in `clean`, and the faulted prefix and reviewed next decision in `untrusted.episode`. The 2,000 pairs need not have 2,000 distinct clean episodes.

## Full-decision supervision (no pairing requirement)

New unified exports add `views/orchestration_supervision.jsonl` and
`decision_supervision_report.json`, SHA256-bound under
`manifest.json.decision_supervision`. The view contains every accepted
canonical decision exactly once, including initial planning, normal
progression, all accepted untrusted next decisions and completion. It preserves
the original O1 prompt and native reviewed reference action exactly.
It does not construct a new reasoning trace from a scenario label, copy private
state into policy inputs, choose a training split, or perform sampling.
The native reference action reasoning is a reviewed decision explanation,
not an independently generated long thinking trace.

Rows with conservative binding or other deterministic issues remain visible
with explicit review flags. These checks are not a semantic judge. The report
also audits source, primitive, Macro and assigned tool coverage and reports
completion literal presence descriptively (not a rejection criterion).
Run a read-only diagnostic on an existing frozen dataset with:

    python -m environment.data_export.decision_supervision --output-dir PATH/unified

No existing dataset is rewritten by this command. Scene-level splits and
clean/untrusted mixing are the downstream trainer's responsibility.

## Field-level repair scope

For task-aware scenes, repair requests record direct source-schema candidates for
the public verification attribute (or outstanding handoff fields), their
acquisition tools, direct consumer fields and conservative graph reachability.
A schema candidate is not proof of a subject/value or an independently
verified source. The full executable Macro contract remains authoritative;
we do not silently slice operators or remove required tools. Grouped field
requests remain distinct in the teacher progress projection. Long repair
instructions retain their source/key/tool/output clauses instead of silently
truncating them; the author guard rejects instructions above the bounded
4500-character limit. The supervision audit counts selected repair fields
and candidate acquisition tools. These private routing hints are not extra
policy input fields.

## Supervision quality and structured Thinking

Read-only graph, scheduling and supervision coverage audit:

    python -m environment.data_export.supervision_quality --output-dir PATH/unified

Reference waves remain unchanged. Max legal batch width is descriptive;
maximal parallelism is not always the best evidence-acquisition decision.
Task progress includes conservative excerpts of explicitly reported claims.
Unparsed fields do not establish missing evidence and no claim is treated as
verified merely because it was reported.

For Stage 1 thinking-enabled SFT, construct semi-structured Thinking offline:

    python -m environment.data_export.decision_thinking --input-dir PATH/unified --output-dir PATH/analysis_structured_pilot --limit-per-state 10

Remove the limit for a full pass into a fresh directory. No API, Author,
Critic, revisions, model or workers configuration is needed. Selection
retains the previous deterministic decision-ID ordering. The manifest audit
checks the canonical input. Join the selected action to its frozen reward
state and claim snapshot; re-extract claims from actual public report slots
before emitting them. Use the existing reviewed action reasoning as the
assessment, not independently collected reasoning. Bound dispatch operation,
fields, source/tool obligations and observable prerequisites are expressed
as planned work, not completed results. Emit a disputed pair only when both
claims can be located. Parser abstention is not missing evidence. No Gold,
private graph identifiers, hidden future results or provenance labels are
copied. Verification focus may reuse the reviewed public handoff justification.

The new schema is maestro.structured_decision_analysis.v3.
`full_response_supervision.jsonl` contains only constructed Thinking + unchanged
Action targets. `structured_analysis.jsonl` records status and coverage without
duplicating the target. Summary distinguishes constructed from independently
reviewed; it is not proof of semantic correctness. No splits, sampling ratios,
tokenization, or mutation of the input. Inspect actual outputs before training.

### Identical observable prompts

The canonical export's `--strict-conflicts` rejects identical full O1 prompts
with distinct executable action contracts (exact `action` and `params` JSON,
including task order, instructions, contexts, models and tools). Different
`reasoning` text alone is reported by `reasoning_only_variant_groups` and does
not block export. The historical `conflicting_prompt_groups` count still
reports all full-reference differences; `action_contract_conflict_groups`
is the stricter export gate. No rows are removed, no semantic equivalence of
paraphrased task instructions is assumed, and this distinction is not a new
reasoning-quality judgment. Training-specific deduplication remains separate.


Structured v2 adds the exact public task goal, delivery progress, selected
ready work and conditional remaining requirements. Separate budgets preserve
normal agreement, explicitly shared source and linked evidence as well as
conflict. Agreement is not independent verification. Joint set overlap
reuses the existing case_id witness only for a selected join with complete
public Results present in its assignment context. Missing anchors abstain.
Unexecuted hidden DAG goals are not serialized; remaining work is conditional
on the public question and the already reviewed rationale. No LLM calls.

Structured v3 ranks all anchored public claims and relations instead of excluding non-parent tasks. A bounded direct Result fallback retains literal singleton IDs, complete ID lists, or marked verbatim excerpts; it does not convert parser abstention into missing evidence. Historical witnesses are limited to explicit lookup-key use and recomputable same-round list overlap tied to a later explicit lookup. Thinking uses three sections (Evidence reasoning, Task progress, Orchestration plan); no full question copy, repeated tools, or generic remaining-goal template. The original reviewed rationale is still retained once in Thinking, and the native Action is unchanged. Diagnostics separately count global claims, direct results, historical links and historical joint witnesses. No LLM calls.

The offline constructor displays audit and construction progress on stderr; the construction bar counts both constructed and requires_review rows. Pass `--no-progress` for quiet automation. JSON summary remains on stdout. Completion counts its explicit final synthesis status in task progress coverage.
