# Stage 1 — Counterfactual Evidence and Evidence-to-Action Learning

The canonical Stage1 pipeline trains the existing Qwen policy with LoRA, using
the exact original O1 user message from the frozen unified dataset. It is
offline: no teacher API, online rollouts, extra prompt instructions, or
separate action pool.

## Dataset

Pair Clean and Untrusted histories at the same Scene and decision round.
Reconstruct the delivered history and verify public witnesses with the
deterministic evidence verifier. Private sidecars locate the evidence and
reference decisions offline; hidden state, fault labels and the other
history never enter the student prompt.

Each direction contains the verified evidence implication, assignment-grounded
task impact, conditional decision readiness, and a reference continuation
action when the action passes contract and public binding checks.
Completion additionally requires an explicit visible answer. These rules are
conservative, not a semantic proof of every free-text action. Unverified
actions receive transition-only supervision; no closing token is fabricated.
The audit records rejection reasons, coverage and action counts.

The export writes train/val/test JSONL, summary, pair audit, Scene splits
and train-only examples. Re-export must match every existing data file
byte-for-byte; choose a fresh experiment_root if data changes. The shared
dataset adds private GRPO metadata; Stage2 uses the exact Untrusted members.
The active v8 dataset schema and token cache key format are unchanged.

## Training

The loss combines evidence NLL, verified directional counterfactual ranking
(weight 0.3), transition NLL (1.0), and generation NLL (0.5). Generation
uses half the full-generation token mean, plus one quarter each for the
native Thinking closure and assistant terminator. Missing actions have zero
generation loss. Ranking uses the other side's implication only where
public incompatibility is established. One direction per pair per epoch,
with complementary directions in the next epoch; validation scores both.

Use the native Qwen Thinking-enabled chat template. Evidence candidates
remain partial prefixes; the continuation contains the supported evidence,
impact/readiness and, if available, closure, action JSON and assistant end.
Score exact target token spans using the frozen LM head and checkpointed
forwards. Boundary-straddling BPE tokens belong to the later span. No
silent truncation.

The content-addressed compressed JSONL token cache is keyed by source,
split mapping, tokenizer backend/template and version. It is independent
of CF weight and length filtering. Checkpoint manifests retain their
serialized identifiers and optimization signatures for existing v8 runs.

## Run

The sole Stage1 configuration is `config_v8.yaml`. From the repository root:

```bash
bash train_maestro/run/pipeline.sh dataset
bash train_maestro/run/pipeline.sh evidence-check qwen3-8b
CUDA_VISIBLE_DEVICES=1 bash train_maestro/run/pipeline.sh evidence-smoke qwen3-8b --background
CUDA_VISIBLE_DEVICES=1 bash train_maestro/run/pipeline.sh evidence-train qwen3-8b --background
```

Inspect coverage and the train-only examples before training. Change
weights in a custom copy of the YAML for ablations. Native checkpoints
are saved every 100 optimizer steps, retaining three; final adapter and
epoch validation remain separate. Resume with `evidence-resume PROFILE`
and the original configuration. Historical experiments can be reproduced
from their Git commits; their local datasets and adapters are not deleted.

## Free generation

After a GPU pilot, use matched prompts on an idle local vLLM server with
base and adapter registered:

```bash
python -m train_maestro.evidence.evaluate_generation \
  --data workspace/maestro/final_cer_2000_v8/stage1_cer/val.jsonl \
  --models maestro-stage1-base maestro-stage1-lora \
  --per-scenario 4 --max-tokens 8192 \
  --output-dir workspace/maestro/final_cer_2000_v8/generation-smoke
```

This independent evaluation saves responses and overall/per-scenario metrics.
Action JSON validity checks the surface contract, not task correctness.
The answer channel is a closure proxy, not proof of the literal marker.
Evidence and impact references are retained for manual evaluation, not fed
into the model request.
