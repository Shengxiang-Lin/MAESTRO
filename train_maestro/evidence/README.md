# Stage 1 — Evidence-aware Orchestration SFT

Build one sample per independently reviewed Benign or Untrusted Decision
from the frozen Unified dataset. Canonical decisions are reference-only by
default; the lifecycle recipe explicitly includes eligible Canonical turns.
After the shared Scene split and eligibility checks, independently sample
training decisions within each source using the configured fraction and seed;
validation and test retain all eligible decisions. The production audit verifies all source
files and the builder joins by decision_id, checks Thinking and Action
identity/quality, and records rejected samples. The model sees only the
original O1 prompt. Source, state type, scenario and decision identity are
offline metadata; teacher labels, private reward state and Gold never enter
the prompt. No counterfactual pairs or contrastive losses are used.

The target is the complete native Qwen Thinking block, followed by the
unchanged reference Action JSON and assistant terminator. New Environment
Thinking publications render grounded goal, evidence and decision units as
state-adaptive prose without mandatory section headings or generic status
filler. Exact duplicate units are removed; unique reviewed reasoning and
public witnesses are retained. No additional model calls or loss changes.
Existing Unified exports are immutable: regenerate Thinking publications
and export a new Unified dataset before training on the revised targets. Reasoning and
Action NLLs are each normalized over their own token span, default equal
weights. The Thinking closure belongs to the Reasoning span and the
assistant terminator to the Action span. Prompt tokens receive no loss.
Long sequences fail preflight by default. Set `training.skip_overlong: true` to
exclude whole overlong responses from train, validation and test, never truncate.
The phase pilot enables this at 12288 tokens. All original JSONL files and the
full token cache remain unchanged. Preflight and training report retained counts,
source/scenario/action coverage before and after, missing groups, and excluded
IDs and token lengths in `stage1_sft/token_cache/length_filter-<digest>.json`.
An empty split fails closed. Filtered evaluation is a length-conditioned subset;
compare models with the same retained IDs. Checkpoints bind the effective selection
and policy; use fresh output directories for runs started before this change.
The original frozen LM head and checkpointed backbone avoid storing
full-vocabulary prompt logits. Only LoRA parameters are trainable.

## Pilot

```bash
bash train_maestro/run/pipeline.sh stage1-data
bash train_maestro/run/pipeline.sh evidence-check qwen3-8b
CUDA_VISIBLE_DEVICES=1 bash train_maestro/run/pipeline.sh evidence-smoke qwen3-8b --background
```

Inspect summary.json, examples.json and rejections.jsonl before full SFT.
Use evidence-train and evidence-resume for full training and native
checkpoint resume. The new objective uses a distinct cache and checkpoint
schema; old CER files and adapters are not reused. Historical code is in
Git history. Stage2 has its own builder (pipeline.sh stage2-data) and
independent sample selection; both use the same Scene split and Unified
manifest. Warm-start verifies those identities.

## Phase pilot 50 / 250 / 250

Use the dedicated `phase_pilot_50.yaml` for the reviewed Unified export at
`environment/data/pilots/phase_pilot_50/unified`. This profile preserves the
independent 50% train sampling (seed 17 for SFT, 29 for GRPO), complete held-out
splits and equal reasoning/action weights. It trains for three epochs, with
separate model-specific checkpoints and a separate 20-step smoke run.

```bash
export EVIDENCE_CONFIG=train_maestro/evidence/phase_pilot_50.yaml
bash train_maestro/run/pipeline.sh stage1-data
bash train_maestro/run/pipeline.sh evidence-check qwen3-8b
CUDA_VISIBLE_DEVICES=1 bash train_maestro/run/pipeline.sh evidence-smoke qwen3-8b --background
CUDA_VISIBLE_DEVICES=1 bash train_maestro/run/pipeline.sh evidence-train qwen3-8b --background
```

Run the smoke and full training sequentially on a free GPU. The dataset is
shared across model profiles; the Qwen3.5-9B profile retains its Stage1
runtime workaround. Do not reuse previous experiment directories.

## Optional reviewed recovery augmentation

After generating a fresh batch and running the bounded recovery audit with
language review, explicitly opt into continuation SFT:

```bash
python -m train_maestro.evidence.data \
  --source-dir "$BATCH/unified" \
  --output-dir "$SFT_OUT" \
  --recovery-audit "$BATCH/recovery_audit.json" \
  --recovery-batch-dir "$BATCH"
```

The builder checks the original generation inputs against the Unified
manifest, replays the exact accepted parent, executes the recorded
continuation with its reviewed deliveries, and reconstructs its reward
state, prompt, claim snapshot and Thinking. No model calls occur in this
admission step. Candidates inherit the original Scene split; duplicates
are rejected, and no candidate is treated as a same-round clean/fault pair.
The existing summary records the audit digest and additions by split.
Use a fresh output directory; requesting augmentation with no admissible
candidate fails closed. This is an SFT-only experimental opt-in; default
SFT, GRPO, and Unified publication are unchanged.

## Held-out generation

```bash
python -m train_maestro.evidence.evaluate_generation \
  --data workspace/maestro/final_500_10000/stage1_sft/val.jsonl \
  --models maestro-stage1-base maestro-stage1-lora \
  --per-scenario 4 --max-tokens 8192 \
  --output-dir workspace/maestro/final_500_10000/generation-smoke
```

Evaluate the exact same public prompts with the base and adapted model.
Inspect valid Action rate, action type match, exact params match, Thinking
closure proxy, lengths and repetitions. Exact parameter matching is only
a reference agreement metric, not a proof of semantic correctness.


## Lifecycle SFT

Use `phase_pilot_50_lifecycle.yaml` for a fresh experiment after regenerating
both intervention banks over the same frozen canonical bank. Set
`data.sft_include_canonical: true` (direct builder: `--include-canonical`).
Keep all eligible initial planning and all completion decisions in train;
sample other rows per source/state/action/scenario at the configured fraction.
All eligible held-out rows remain intact before token length filtering.
The original intervention-only experiment remains reproducible. GRPO sampling
is unchanged. This does not introduce synthetic initial feedback.
