# Counterfactual Evidence Representation Learning

The only maintained evidence pretraining route. Read the frozen Unified Dataset
and verify its manifest and private evidence sidecars. No Environment export
changes, LLM calls, Action imitation, oracle fault classification or KV changes.

A typed Evidence Unit references one or more exact spans in a received Main
history. Requirements: delivery, internal consistency, scope, agreement, origin,
dependency, joint compatibility. Binary labels answer the particular requirement,
not factual truth. The fixed type condition disambiguates the shared classifier;
it is never inserted into the Main prompt. Claim state and provenance guide
comparison; use final replay witnesses for observable violations. Missing proof
or ambiguous alignment is masked. Clean identity alone is not a positive label.
Publicly grounded claim comparisons, explicit handoffs, filters and joint replay
provide positive support. Private reward state only masks affected observed
reports; future tasks, urgency and gold answers are never targets. Exact same
requirement pairs align by report/claim slot and state, not the injected value.

One shared projection and binary classifier: local first/last/mean plus final
history hidden state and interaction; frozen Qwen3 base and LM head, train LoRA
and Evidence Head. Two losses: type-balanced, class-weighted BCE (1.0) and
local cosine-margin contrast (0.3, margin 0.5). Stable same-text units are pulled
together; changed binary labels are pushed apart. Unknown/missing pairs are not
negatives. Scene split and inverse repeated clean-history weights are retained.
Head is discarded after training; only LoRA initializes GRPO.

Run from repository root:
```bash
export DA_UNIFIED_DIR=environment/data/batches/final_500_2000/unified
export RUN_ROOT=workspace/maestro_8b
bash train_maestro_8b/run/pipeline.sh belief-export
cat "$RUN_ROOT/stage1_evidence/summary.json"
BELIEF_MAX_STEPS=20 BELIEF_BATCH_SIZE=1 BELIEF_EVAL_BATCH_SIZE=1 \
  BELIEF_CKPT="$RUN_ROOT/checkpoints/evidence-smoke" \
  bash train_maestro_8b/run/pipeline.sh belief-train
```

Inspect per-type positive/negative unit counts, final witness coverage, changed
and stable matches per split, and overlength exclusions before full training.
An accepted scenario need not yield a verifiable positive counterpart; do not
invent one. All original pairs are preserved in export; rows without units
are excluded in training. Train split must support both labels and, when
contrast is enabled, both stable/changed matches.

Use a fresh checkpoint for full training. Default BF16 frozen base, LoRA rank
32 alpha 64, 12,288 tokens, one epoch, LoRA LR 1e-5, head LR 2e-4, row batch
size 2, gradient accumulation 2. A pair has two decoder histories; no
truncation, use one visible GPU. For ablation set BELIEF_CF_WEIGHT=0 (BCE only)
or BELIEF_EVIDENCE_WEIGHT=0 (contrast only); pure GRPO has no warm-start.
Native Transformers Trainer + Unsloth; actual GPU memory and final policy
benefit require empirical validation. Old v3 rows/checkpoints must be rebuilt.

Contrast-only ablation samples only rows with aligned contrastive matches (the validation split remains unchanged); the excluded unpaired count is recorded in the checkpoint manifest.
