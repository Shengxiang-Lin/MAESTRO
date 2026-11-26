# Training commands

Run from repository root. Set MODEL, DA_UNIFIED_DIR, RUN_ROOT and optionally DA_SPLIT_MAP in run/config.env or the shell. Both stages use the same Scene split; the unified input must include SHA256-bound private context.

## Stage1

    bash train_maestro_8b/run/pipeline.sh belief-export
    cat workspace/maestro_8b/stage1_evidence/summary.json
    BELIEF_MAX_STEPS=20 BELIEF_MAX_LENGTH=12288 BELIEF_CKPT=workspace/maestro_8b/checkpoints/evidence-smoke bash train_maestro_8b/run/pipeline.sh belief-train

After inspecting coverage, run the full Stage1 with a fresh checkpoint path:

    mkdir -p workspace/maestro_8b/logs
    nohup bash train_maestro_8b/run/pipeline.sh belief-train > workspace/maestro_8b/logs/stage1-train.log 2>&1 &
    tail -f workspace/maestro_8b/logs/stage1-train.log

Default max length 12288, one epoch, LoRA LR 1e-5, head LR 2e-4; BF16 frozen backbone (BELIEF_BF16_FULL=0 for optional NF4; requires bitsandbytes>=0.46.1), Unsloth FastLanguageModel + native Transformers Trainer with custom evidence loss. No Action imitation. The collator flattens paired and singleton histories into one dynamically padded decoder batch. BELIEF_BATCH_SIZE and BELIEF_EVAL_BATCH_SIZE independently control training and validation row counts; defaults are 2, with gradient accumulation 2 (effective batch size 4). Validation reports its own tqdm progress. The pipeline disables optional Unsloth statistics by default; monitor peak GPU memory. BELIEF_RELATION_WEIGHT=0 and BELIEF_CF_WEIGHT=0 enable state-only ablations. The checkpoint includes an adapter, evidence head, manifest and validation metrics.

## Stage2 full method

After Stage1 exits, export DASHSCOPE_API_KEY securely, then run the Stage2 command. The pipeline validates inputs and automatically starts or reuses the dedicated rollout server:

    DA_PILOT_NEW_TOKENS=4096 bash train_maestro_8b/run/pipeline.sh stage2

This checks the Stage1 adapter and shares its Scene split. Warm-start runs use workspace/maestro_8b/stage2_evidence and stage2-evidence-global-v6-untrusted-{pilot,grpo} checkpoints, isolated from pure GRPO. Stage2's underlying native TRL implementation is unchanged. The all command runs both stages sequentially; the rollout server is started only after Stage1 has finished.

## Pure GRPO control (no warm-start)

    unset STAGE1_BELIEF_ADAPTER
    bash train_maestro_8b/run/pipeline.sh prepare-grpo
    bash train_maestro_8b/run/pipeline.sh grpo

Optional diagnostics: `preflight` checks inputs and starts/reuses vLLM without training; `judge` probes the API; `pilot` runs a small training test and automatically ensures vLLM. No separate terminal is required.

Default: BF16 LoRA rank 32 alpha 64, 8 generations per prompt, DAPO loss, KL 0.01, DeepSeek v4.1 Flash Judge. See policy/grpo_config.yaml for GPU placement and batch settings. Don't resume checkpoints across different initialization or reward objectives. Pilot must produce valid actions and nonzero within-group reward variance before full training.

The v6 Judge uses fresh default cache/checkpoint names. Existing unified exports and Scene split maps can be reused. Do not resume earlier Judge optimizers or use their caches. Review evidence findings, severity, uncapped reward and group variance in reward_diagnostics.jsonl before full training.

Inspect actual pilot rewards (including valid-only variance, per-dimension scores and severity/cap counts):

    bash train_maestro_8b/run/pipeline.sh audit-pilot
    python -m train_maestro_8b.data.audit_rewards --input /path/to/checkpoint

Stage2 is Untrusted-only in every split (prepared schema v3). Existing mixed-source data must be rebuilt once (`SKIP_COMPLETED=0 bash train_maestro_8b/run/pipeline.sh prepare-grpo`). The original unified export and Stage1 data are unchanged. The checked-in topology uses GPU 0 for vLLM and GPU 1 for DDP; change distributed.train_gpus to 2 or 3 for three/four cards. Per-device batch 1, accumulation 8, K=8. Pilot and full checkpoints use `stage2-global-v6-untrusted-{pilot,grpo}` to isolate old mixed-source runs.

## Managed rollout server

`grpo` and `pilot` automatically run preflight, launch vLLM on the configured rollout GPU if needed, wait for HTTP health, then start DDP. `preflight` alone only checks and starts the service. A managed service remains running for subsequent commands; stop it with `bash train_maestro_8b/run/pipeline.sh stop-vllm` before freeing the GPU or changing model/config. Logs: `$RUN_ROOT/rollout_service/vllm.log`; startup timeout: `GRPO_VLLM_STARTUP_TIMEOUT` (600 seconds by default). If startup fails the trainer does not start. A foreign process on the port is never killed or implicitly reused. For manual foreground debugging, use `serve-vllm` in another terminal and `GRPO_AUTO_SERVE=0` for preflight/pilot/grpo. Do not run multiple training jobs concurrently against one rollout server.

### FlashInfer compatibility

On Python runtimes where `array.array[int]` is unsupported, both managed and manual vLLM startup apply a narrowly scoped, idempotent repair to the known `_fd_ancillary` return annotation in the installed `flashinfer/comm/fd_exchange.py`, if that exact eager annotation is present. The original is saved beside it as `fd_exchange.py.bak`. Upstream-fixed versions, postponed annotations and dry runs are left untouched. No package upgrades, CUDA changes or communication-kernel modifications are performed. If necessary, restore the backup after stopping the server (or reinstall the original FlashInfer build). Use the same activated Python environment for the launcher and vLLM.

## Configuration precedence

`policy/grpo_config.yaml` owns Stage2 hyperparameter defaults (including epochs=1 and Judge workers=8). `DA_GRPO_CONFIG` selects a custom YAML. Only intentional overrides in `run/config.env` or exported variables such as `GRPO_EPOCHS=2` override it, with exported values winning. Direct Python CLI options override YAML only when supplied. `MODEL`, `DA_DATA`, and `DA_GRPO_CKPT` can override YAML paths; an explicit `RUN_ROOT` relocates default pipeline data/checkpoints. Pilot-only step/row/token overrides and operational settings remain in the shell. Preflight receives the same arguments as the actual trainer, including pilot overrides. `plan-gpus` reflects effective generation/microbatch/accumulation settings. To verify epochs without training: `bash train_maestro_8b/run/pipeline.sh preflight`.

## Global Judge v6 semantic evaluation reference

The Judge receives the original O1 question and exact delivered history (static tutorial compacted), plus two reward-only references:
- historical_assessment: completed reference work, material observable repair needs and conflicts/partial deliveries, overlapping evidence origins and revisions. Ordinary unverified states are not faults. Explicit public witnesses are extracted only when a report can be mapped unambiguously; otherwise inspect the actual history. No hidden fault type or raw World records.
- remaining_work: unfinished/repair goals with semantic constraints, inputs/outputs, dependencies, readiness and source capability/schema. Completed work is not repeated as an operator chain. The reference is one valid decomposition, not a teacher action or mandatory sequence.

For COMPLETE only, include the typed reference final answer. Delegation requests contain no reference answer or hidden future values. The same pre-action reference is shared by all candidates; only COMPLETE gets the extra answer check. No raw operator IDs, full claim graph, positional tables, identifier alias dictionaries or scoped raw World facts are sent. Full original environment artifacts stay on disk for other workflows. The student input, three scoring dimensions, format gate, weights, caps, and independent per-candidate requests are unchanged. This is a semantic redesign, not lossless compression, so verify score quality with a pilot before full GRPO.

Use fresh v6 cache/checkpoint paths. Existing prepared Parquet and private evidence files are reusable without re-export. No previous Judge versions or runtime compatibility modes are maintained (historical commits remain in Git).

```bash
bash train_maestro_8b/run/pipeline.sh audit-context
bash train_maestro_8b/run/pipeline.sh pilot
bash train_maestro_8b/run/pipeline.sh audit-judge
```
Audit-context builds the actual references without model loading or API calls. It reports private context and visible prompt character distributions, system rubric size, per-module sizes, and serialized delegation/completion request sizes excluding candidate text. It does not reconstruct old Judge versions; compare against the saved v5 audit. API usage logs contain actual provider-reported token counts, latency, statuses and retry counts (missing usage is null).
