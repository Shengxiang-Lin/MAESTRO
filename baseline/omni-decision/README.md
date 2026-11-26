# Omni-Decision (training-free, O1-adapted)

## Interface fixes (v3)

Models, tools, U/F/E/C semantics and evidence acceptance rules remain unchanged.
The adapter canonicalizes exact existing source/report IDs and serializes JSON
fact values losslessly. Missing source IDs are inferred only when an exact quote
matches exactly one successful observation of the specified report. Unknown IDs,
ambiguous sources and unsupported quotes never become facts. Per-item malformed
updates are rejected and logged without discarding valid updates in the batch.
Review format exhaustion is recorded as a diagnostic with no evidence accepted.

Pending rechecks may be partial: omitted/invalid atoms stay pending, and conflicting
duplicate verdicts are rejected rather than voted. Each eligible atom is attempted
at most once per refresh, so omission cannot cause an infinite refresh loop.
Repeated source context is sent once per batch, with full text and stable links.

For local vLLM main/critic calls, the adapter loads the existing local tokenizer
and server context limit from the model registry. The full chat template, state,
source metadata, retry margin and output reserve are included in preflight.
Review observations and pending batches are split to fit; text is not silently
truncated. Actual max_tokens is capped to remaining space. Unverifiable content
stays unverified. A task/state that cannot fit even without observation text
stops explicitly as forced, never PASS. No larger server or different model is used.

Use the *_v3.yaml configs for independent result directories. Already-running
v2 processes keep their imported code and existing result directories.
Tests include wire normalization, conservative rejection, partial pending,
source deduplication, bounded refresh and token-budget splitting.


## Migration fixes (v2)

The method remains an inference-only adaptation of the paper's U/F/E/C ledger,
critic and deterministic reducer; model roles, tools and task budgets are unchanged.
No voting, confidence thresholds, extra model roles or training are introduced.

- `ready` checks both blocking needs and required fact/computation slots, as in
  `empty(U_blocking) && complete(F) && empty(C)`. Only explicitly supplementary
  needs may remain open. Initialization must cover all requested answer fields.
- Evidence delivered before its prerequisites is retained as pending. When those
  prerequisites become usable, the critic revalidates the original source and
  entity bindings before the reducer commits it. It is never blindly promoted.
  Explicitly reopened evidence cannot automatically close its need again.
- The adapter reads actual tool observations from delivered SubAgent traces, with
  stable source IDs and tool parameters. Supported updates cite those observations;
  generated trace summaries cannot count as evidence. Long observations are split
  into transient review windows without discarding text (8,000 characters per
  fragment; 16,000 source characters per window). These are transport bounds, not
  evidence acceptance thresholds. The critic still has to check entailment,
  requested sources, units and contradictions; a matching quote is not truth.
- Planner/finalizer context uses current usable facts and their evidence, open
  needs and conflicts, not the append-only audit history or report conclusions.
  Full ledger snapshots remain in trajectory records.
- Blocked completion includes a concrete gap diagnosis. Replanning uses the
  existing bounded JSON/schema retry budget. Exhausted finalization revisions
  return the current candidate marked forced with `revision_budget_exhausted`,
  rather than looping through generic errors. Forced answers are not PASS.

Review still occurs at the delivered SubAgent-batch boundary: this preserves O1's
executor and parallelism, but does not intervene inside a running SubAgent.
The planner projection scales with the live needs/current evidence, rather than
being a fixed token cap. Text-only critics can still accept incorrect tool output.
These fixes do not establish an accuracy improvement without new matched runs.

Use the `*_v2.yaml` configs for fresh results; existing final logs are not reused.
Trajectory `decision_record.method` is `omni-decision-tf-v2`.

Paper: [Omni-Decision: Evidence-Ledger Planning for Omni-Modal Agents](https://arxiv.org/abs/2607.11433).
Independent inference-only adaptation, not the full State-SFT / Decision-RL model.

The task-local ledger maintains needs, facts, evidence and conflicts (U/F/E/C).
The same metered Main LLM initializes the needs and reviews only newly delivered
Sub-Agent reports. Deterministic deltas retain evidence provenance and prerequisite
values. Report agreement is not proof of truth. Main receives the ledger and latest
reports instead of the full history. A closure check and Answer Critic guard complete;
a blocked completion replans once in the same round. A best-effort final-round
answer is explicitly marked forced if closure fails. All critics reuse O1's JSON parser, validate the schema against a staged ledger,
and retry malformed outputs at most twice (three generations total). Failed
outputs and stage names are logged. Exhausted format retries fail the task;
semantic verdicts are not retried and there is no silent O1 fallback.

Reuses O1 delegate/complete tools, parallel execution, action schema, model registry,
runner, evaluation, task budget and cost logging. No oracle inputs or training.

## Run from repository root

    python baseline/omni-decision/bench_omni_decision_omnigaia.py \
      --config baseline/omni-decision/config/omnigaia/final/omni_decision_omnigaia_qwen3_8b_qwen37_flash.yaml

Add `--max-tasks 3 --max-concurrency 1` for a smoke test.
Use `--tasks`, `--task_ids_file`, or `--skip_completed` as in O1.
MM-BrowseComp uses the same entrypoint and its own final YAML.

Final configs mirror O1 model/tool settings and frozen task IDs, with separate
log paths. Local model paths are inherited and must match the running machine.
Critic and Planner share the configured Main model and cost monitor.

Trajectories include `decision_record` with ledger snapshots, new report IDs,
gate outcome and forced-answer flag. Compare accuracy, calls, tokens, latency,
cost and forced answers. This is not a claim of official reproduction.

## Tests

    python -m unittest discover -s baseline/omni-decision -p 'test_*.py'

Reducer tests need no API or model weights.
