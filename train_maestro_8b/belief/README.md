# Stage 1 — Counterfactual Evidence Representation Learning

The only maintained Stage1 training path. No expert Action imitation or
risk-steered KV cache. Read the frozen unified Environment dataset, verify
hashes, replay clean visible evidence with the Environment auditor and join
published untrusted pre-action snapshots. State/relationship supervision
comes from visible evidence, not oracle fault correctness. Unknown spans
and relation labels are masked. Report-level missing deliveries are retained
as partial evidence. Clean/faulty histories are matched by Scene and round;
matched claims with unchanged state and text receive JS consistency, changed
states receive paired cross entropy. This is not DPO or an action preference.

## V2 supervision

Re-export `maestro.claim_evidence.v2` from the existing frozen unified dataset
(no Environment regeneration). The exporter retains exact visible text and
aligns by public record slot, entity, field alias and typed value. Summary
claims can disagree with the Result; Record N only resolves the subject.
Agreement means a matching comparable assertion, never independent evidence
or factual correctness. Relations are agreement, contradiction, directed
dependency; unknown edges are masked. Semantic clique edges are weighted
by inverse group size. The four possible states remain in the schema but
classes absent from the training split are masked from the classifier loss
and predictions. State/semantic weights are estimated only from train data.
Counterfactual invariance/revision are averaged separately and scaled by
train-row prevalence so rare revisions are not overwhelmed. Summary JSON
reports raw/aligned/masked counts separately by source and split. No new
labels are generated from hidden world values or unparsed prose.


Train the same Qwen3-8B LoRA projections as Stage2 with a lightweight
contextual evidence head. Loss: state CE + 0.5 masked relation BCE + 0.3
counterfactual loss. Freeze the base and LM head. Only the adapter transfers;
the evidence head is not needed during GRPO or inference.

## Run

    bash train_maestro_8b/run/pipeline.sh belief-export
    cat workspace/maestro_8b/stage1_evidence/summary.json
    BELIEF_MAX_STEPS=20 BELIEF_CKPT=workspace/maestro_8b/checkpoints/evidence-smoke \
      bash train_maestro_8b/run/pipeline.sh belief-train

Stage1 uses Unsloth FastLanguageModel + native Transformers Trainer with custom
compute_loss and exact-span pair collation. No SFT token-label loss or packing.
Trainer manages optimization, accumulation, scheduling, logging and epoch evaluation;
only the final PEFT adapter and separate evidence head are saved. Single visible GPU.
Ordinary decoder checkpointing is enabled; activation offload is not enabled. GPU behavior requires empirical validation.

Use a new directory for full training; default one epoch, LoRA LR 1e-5,
head LR 2e-4, BF16 frozen base, 12,288-token max prompt. Optional NF4: BELIEF_BF16_FULL=0 requires bitsandbytes>=0.46.1. Each row contains one or two histories. The collator flattens all histories
in a microbatch, dynamically right-pads to its longest sequence, and runs
one batched decoder forward. Span and pair indices stay local to each row;
losses are averaged over rows. Train and eval batch sizes are independently
configurable (both default 2 in pipeline.sh), with gradient accumulation 2.
Validation displays a sample-level tqdm bar. The pipeline disables optional
Unsloth statistics by default. Monitor CUDA peak memory and throughput. No prompt
truncation. Review masked/empty claims and per-state/relation/pair support;
a missing category cannot establish learning for that category.

Stage2 warm-start (new checkpoint paths, same split map; start rollout server
separately after Stage1 to avoid competing for GPU memory):

    export STAGE1_BELIEF_ADAPTER=workspace/maestro_8b/checkpoints/stage1-evidence/adapter
    export DA_SPLIT_MAP=workspace/maestro_8b/stage1_evidence/splits.json
    export DA_GRPO_CKPT=workspace/maestro_8b/checkpoints/stage2-evidence-global-v2-grpo
    export DA_PILOT_CKPT=workspace/maestro_8b/checkpoints/stage2-evidence-global-v2-pilot
    bash train_maestro_8b/run/pipeline.sh prepare-grpo
    bash train_maestro_8b/run/pipeline.sh preflight
    bash train_maestro_8b/run/pipeline.sh pilot
    bash train_maestro_8b/run/pipeline.sh grpo

Unset STAGE1_BELIEF_ADAPTER for the pure Global GRPO control. Do not resume
an unrelated optimizer or reuse the old report-level checkpoint. Actual
8B GPU and end-to-end task success need empirical validation.

## Evidence v3

Attach the frozen private evidence products (see environment/data_export/README.md), then re-run belief-export into a fresh directory. All original decision pairs are retained even when one side lacks grounded claims. Entirely unsupervised rows are excluded by the trainer; missing labels do not create artificial facts. Grounded candidates are checked against actual public text; untrusted structured reports take precedence over execution products. Slot changes are audit metadata, not an additional loss. The State, Relation and Counterfactual objectives and Stage2 adapter contract are unchanged.

## Grounding and focused state supervision

Cited event Summary claims reuse the source-local evidence parser and exact
character offsets. Re-export Stage1 from frozen data; the summary now reports
state alignment rates, mask reason codes and absent state support per split.
For realized I1–II3 coverage, re-export the unified data from the matching
existing Environment generation journals (no LLM calls). Older frozen Cases
without realized scenario metadata remain `unknown`; no target label is guessed.
Scene split and pair membership are unchanged. State loss preserves all
non-unverified claims, positive relation endpoints and matched content/state
changes at full weight, and weights other claims at 0.25 within each history.
Set `BELIEF_BACKGROUND_WEIGHT=1` for the unweighted relevance ablation.
No claims, context tokens, relation or counterfactual labels are deleted.
Class weights remain train-only; inspect minority validation/test support before
interpreting macro-F1. This does not add a constraint-violation objective.
