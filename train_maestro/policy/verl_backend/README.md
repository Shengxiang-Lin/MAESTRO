# Native verl V1 Separate Async + Hybrid Switching

This adapter targets upstream verl commit
`22a8903ae6e661adc19ea9f8af2b9397eb5773c9`. Install in a separate environment
using the upstream checked-in uv.lock and fsdp/vllm extras, not the existing
Unsloth/TRL environment. Example from the MAESTRO repository:

```bash
git clone https://github.com/verl-project/verl.git ../verl
git -C ../verl checkout 22a8903ae6e661adc19ea9f8af2b9397eb5773c9
cd ../verl
uv sync --frozen --all-packages --extra fsdp --extra vllm
source .venv/bin/activate
cd ../MAESTRO
```

Keep the source checkout and the environment together; the exact locked
CUDA/PyTorch wheel support must be checked on the host. Export the existing
Judge API key in this environment. No Stage1 training changes are needed.

```bash
# Shared dataset already produced by pipeline.sh dataset.
bash train_maestro/run/pipeline.sh verl-check qwen3-8b
CUDA_VISIBLE_DEVICES=0,1 bash train_maestro/run/pipeline.sh verl-pilot qwen3-8b
# Warm-start smoke using actual Stage1 adapter (separate output):
CUDA_VISIBLE_DEVICES=0,1 bash train_maestro/run/pipeline.sh verl-pilot qwen3-8b \
  --stage1-adapter /path/to/cer-epoch1/adapter --output-dir /path/to/verl-cer-smoke
# Full method:
CUDA_VISIBLE_DEVICES=0,1 bash train_maestro/run/pipeline.sh verl-stage2 qwen3-8b
# Pure base control:
CUDA_VISIBLE_DEVICES=0,1 bash train_maestro/run/pipeline.sh verl-grpo qwen3-8b
```

Default 1 trainer GPU + 1 standalone rollout GPU; trainer GPUs also serve
generation between training iterations. Ray assigns devices in the visible
pool, not fixed physical device roles. Four-card example:
`CUDA_VISIBLE_DEVICES=0,1,2,3 ... verl-stage2 qwen3-8b --trainer-gpus 2 --rollout-gpus 2`.
Use `--no-hybrid-switch` for the same separate-async backend without switching
if memory or transition costs are excessive. No automatic fallback.

FSDP2 BF16 LoRA actor, native GRPO, no reference KL, decoupled rollout
correction with token IS, 8 candidates/group, 4 prompt groups per mini-batch,
2 optimizer updates per weight-sync iteration, save every 5 iterations
(10 optimizer updates), keep two actor checkpoints with native LoRA-only model state and optimizer state. Native V1's step count is
not the previous TRL step count. The separate NCCL engine uses merged
HF-keyed weights, so each standalone refit transfers full weights, not only
LoRA deltas; learner still trains LoRA. Switching introduces refit/offload
costs and can be slower. These settings are pilot choices, not exact TRL
objective equivalence. Qwen3.5 requires a separate smoke.

A minimal public parquet is a deterministic projection of the existing CER
Untrusted members; no separate data synthesis. Private evaluator context is
stored in a separate sidecar read only by a bounded reward worker. V8
structural checks, scores, weights and retries stay unchanged. Exhausted
Judge retries raise to V1 AgentLoopTQ, which marks the prompt failed after
all siblings settle; native async replay buffer drops/refills it. DAPO
filtering drops all equal-reward groups. No fake negative rewards. Review
`verl_rewards.jsonl` and upstream native metrics:
```bash
python -m train_maestro.policy.verl_backend.reward /path/to/run/verl_rewards.jsonl
```
Audit counts scored groups, not trained groups. Native refill changes
effective sample count; exact one pass through the pool is not guaranteed.

Full runs use model-specific output roots, isolated from TRL. For matching
native checkpoints use the same command/config plus `--resume`. Resume
requires identical data, settings and Stage1 initialization, and a committed
checkpoint tracker. Native replay-buffer restoration depends on the
installed TransferQueue checkpoint support. The launcher has no custom
checkpoint implementation or PEFT export/merge utility yet. Checkpoint
layout is verl-native, not TRL `final_adapter`; validate inference export
before benchmark use.

CPU contracts and config composition do not establish CUDA, NCCL, Ray,
offload, Stage1 rollout parity or resume correctness. Before a long run,
verify the pilot's native actor/replay-buffer metrics and a saved checkpoint.
The earlier TRL commands remain untouched for historical experiments.
