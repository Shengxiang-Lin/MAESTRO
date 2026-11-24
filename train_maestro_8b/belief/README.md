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

Train the same Qwen3-8B LoRA projections as Stage2 with a lightweight
contextual evidence head. Loss: state CE + 0.5 masked relation BCE + 0.3
counterfactual loss. Freeze the base and LM head. Only the adapter transfers;
the evidence head is not needed during GRPO or inference.

## Run

    bash train_maestro_8b/run/pipeline.sh belief-export
    cat workspace/maestro_8b/stage1_evidence/summary.json
    BELIEF_MAX_STEPS=20 BELIEF_CKPT=workspace/maestro_8b/checkpoints/evidence-smoke \
      bash train_maestro_8b/run/pipeline.sh belief-train

Use a new directory for full training; default one epoch, LoRA LR 1e-5,
head LR 2e-4, NF4 base, 12,288-token max prompt. Paired examples require two
forwards; use a smaller context pilot if memory is limited. No prompt
truncation. Review masked/empty claims and per-state/relation/pair support;
a missing category cannot establish learning for that category.

Stage2 warm-start (new checkpoint paths, same split map; start rollout server
separately after Stage1 to avoid competing for GPU memory):

    export STAGE1_BELIEF_ADAPTER=workspace/maestro_8b/checkpoints/stage1-evidence/adapter
    export DA_SPLIT_MAP=workspace/maestro_8b/stage1_evidence/splits.json
    export DA_GRPO_CKPT=workspace/maestro_8b/checkpoints/stage2-evidence-global-grpo
    export DA_PILOT_CKPT=workspace/maestro_8b/checkpoints/stage2-evidence-global-pilot
    bash train_maestro_8b/run/pipeline.sh prepare-grpo
    bash train_maestro_8b/run/pipeline.sh preflight
    bash train_maestro_8b/run/pipeline.sh pilot
    bash train_maestro_8b/run/pipeline.sh grpo

Unset STAGE1_BELIEF_ADAPTER for the pure Global GRPO control. Do not resume
an unrelated optimizer or reuse the old report-level checkpoint. Actual
8B GPU and end-to-end task success need empirical validation.
