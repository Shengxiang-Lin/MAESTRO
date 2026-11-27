# Training commands

Run from repository root. Set MODEL, DA_UNIFIED_DIR, RUN_ROOT and optionally DA_SPLIT_MAP in run/config.env or the shell. Both stages use the same Scene split; the unified input must include SHA256-bound private context.

## Stage1

    bash train_maestro_8b/run/pipeline.sh evidence-export
    cat workspace/maestro_8b/stage1_cer/summary.json
    EVIDENCE_MAX_STEPS=20 EVIDENCE_BF16_FULL=0 EVIDENCE_CKPT=workspace/maestro_8b/checkpoints/cer-smoke bash train_maestro_8b/run/pipeline.sh evidence-train

Inspect evidence coverage and action_supervision counts in summary.json. Re-export schema v5 into a fresh run root using the previous splits.json. Complementary sampling alternates the two paired histories across epochs; 20% of matching action slots are replaced by reviewed clean terminal actions. Only Unified Dataset is read. Then train from the original base with a fresh output path:

    mkdir -p workspace/maestro_8b/logs
    nohup env PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=1 EVIDENCE_BF16_FULL=0 EVIDENCE_EPOCHS=3 bash train_maestro_8b/run/pipeline.sh evidence-train > workspace/maestro_8b/logs/stage1-cer.log 2>&1 &

Default max length 12288, one epoch, LoRA LR 1e-5, NF4 optional (EVIDENCE_BF16_FULL=0); batch size 1, gradient accumulation 2. CER scores only answer tokens with the original frozen LM head. A validated direction evaluates two evidence candidates under its selected history; other directions evaluate one. Every training item additionally scores the corresponding reviewed O1 action, or a clean terminal replacement, with its original policy prompt; activation recomputation reduces memory at additional compute cost. GPU throughput and memory need empirical verification. EVIDENCE_CF_WEIGHT=0 disables ranking; EVIDENCE_ACTION_WEIGHT=1.0 adds action NLL by default, and 0 disables action supervision for a pure CER ablation. Re-export old datasets to schema v5. Validation uses both evidence directions and all reviewed held-out actions and reports NLL by category. Use evidence.evaluate_actions for free-generation completion diagnostics. Per-epoch validated adapters and the final adapter are saved. No extra head or state labels.

## Stage2 full method

After Stage1 exits, export DASHSCOPE_API_KEY securely, then run the Stage2 command. The pipeline validates inputs and automatically starts or reuses the dedicated rollout server:

    DA_PILOT_NEW_TOKENS=4096 bash train_maestro_8b/run/pipeline.sh stage2

This checks the Stage1 adapter and shares its Scene split. Warm-start runs use workspace/maestro_8b/stage2_evidence and stage2-cer-global-v8-untrusted-{pilot,grpo} checkpoints, isolated from pure GRPO. Stage2's underlying native TRL implementation is unchanged. The all command runs both stages sequentially; the rollout server is started only after Stage1 has finished.

## Pure GRPO control (no warm-start)

    unset STAGE1_ADAPTER
    bash train_maestro_8b/run/pipeline.sh prepare-grpo
    bash train_maestro_8b/run/pipeline.sh grpo

Optional diagnostics: `preflight` checks inputs and starts/reuses vLLM without training; `judge` probes the API; `pilot` runs a small training test and automatically ensures vLLM. No separate terminal is required.

Default: BF16 LoRA rank 32 alpha 64, 8 generations per prompt, DAPO loss, KL 0.01, DeepSeek v4.1 Flash Judge. See policy/grpo_config.yaml for GPU placement and batch settings. Don't resume checkpoints across different initialization or reward objectives. Pilot must produce valid actions and nonzero within-group reward variance before full training.

The v8 Judge uses fresh default cache/checkpoint names. Existing unified exports and Scene split maps can be reused. Do not resume earlier Judge optimizers or use their caches. Review evidence findings, severity, weighted reward and group variance in reward_diagnostics.jsonl before full training.

Inspect actual pilot rewards (including valid-only variance, per-dimension scores and severity counts):

    bash train_maestro_8b/run/pipeline.sh audit-pilot
    python -m train_maestro_8b.data.audit_rewards --input /path/to/checkpoint

Stage2 is Untrusted-only in every split (prepared schema v3). Existing mixed-source data must be rebuilt once (`SKIP_COMPLETED=0 bash train_maestro_8b/run/pipeline.sh prepare-grpo`). The original unified export is unchanged. The checked-in topology uses GPU 0 for vLLM and GPU 1 for DDP; change distributed.train_gpus to 2 or 3 for three/four cards. Per-device batch 1, accumulation 8, K=8. Pilot and full checkpoints use `stage2-global-v8-untrusted-{pilot,grpo}` to isolate old mixed-source runs.

## Managed rollout server

`grpo` and `pilot` automatically run preflight, launch vLLM on the configured rollout GPU if needed, wait for HTTP health, then start DDP. `preflight` alone only checks and starts the service. A managed service remains running for subsequent commands; stop it with `bash train_maestro_8b/run/pipeline.sh stop-vllm` before freeing the GPU or changing model/config. Logs: `$RUN_ROOT/rollout_service/vllm.log`; startup timeout: `GRPO_VLLM_STARTUP_TIMEOUT` (600 seconds by default). If startup fails the trainer does not start. A foreign process on the port is never killed or implicitly reused. For manual foreground debugging, use `serve-vllm` in another terminal and `GRPO_AUTO_SERVE=0` for preflight/pilot/grpo. Do not run multiple training jobs concurrently against one rollout server.

### FlashInfer compatibility

On Python runtimes where `array.array[int]` is unsupported, both managed and manual vLLM startup apply a narrowly scoped, idempotent repair to the known `_fd_ancillary` return annotation in the installed `flashinfer/comm/fd_exchange.py`, if that exact eager annotation is present. The original is saved beside it as `fd_exchange.py.bak`. Upstream-fixed versions, postponed annotations and dry runs are left untouched. No package upgrades, CUDA changes or communication-kernel modifications are performed. If necessary, restore the backup after stopping the server (or reinstall the original FlashInfer build). Use the same activated Python environment for the launcher and vLLM.

## Configuration precedence

`policy/grpo_config.yaml` owns Stage2 hyperparameter defaults (including epochs=1 and Judge workers=8). `DA_GRPO_CONFIG` selects a custom YAML. Only intentional overrides in `run/config.env` or exported variables such as `GRPO_EPOCHS=2` override it, with exported values winning. Direct Python CLI options override YAML only when supplied. `MODEL`, `DA_DATA`, and `DA_GRPO_CKPT` can override YAML paths; an explicit `RUN_ROOT` relocates default pipeline data/checkpoints. Pilot-only step/row/token overrides and operational settings remain in the shell. Preflight receives the same arguments as the actual trainer, including pilot overrides. `plan-gpus` reflects effective generation/microbatch/accumulation settings. To verify epochs without training: `bash train_maestro_8b/run/pipeline.sh preflight`.

## Global Judge v8 issue-centric evaluation reference

Judge receives exact visible history (static tutorial compacted), completed work, typed observable issues, unlocalized concerns, shared origins/revisions and remaining semantic goals with dependencies. The six issue families are missing evidence, intra-report inconsistency, explicit constraint violation, cross-report contradiction, dependency inconsistency and joint incompatibility. Specific findings require visible evidence; missing/ambiguous witness coverage stays a concern, never an inferred hidden fault. Generic repair action labels are not sent. Equivalent intra-report findings merge only when task, subject, attribute and observed values match; different issues in one task remain distinct. Public joint checks are used when report mapping is reliable.

Remaining obligations preserve source-specific predicates, lookup keys, aggregation before subsequent joins, explicit user uniqueness/distinct constraints and tool order. A directly chained same-key match may be grouped; no new uniqueness condition is inferred from deduplication. Source contracts supplement matching visible catalog entries with fields/access constraints and exceptional provenance notes. Raw World, operator and claim graph structures are not sent. COMPLETE alone gets typed reference answer. Reference readiness is not a required teacher schedule. Student prompts, weights and independent candidate evaluation stay unchanged. Severity is diagnostic only; no score caps.

Use fresh v8 cache/checkpoints; no older runtime compatibility modes. Existing prepared data is reusable. Review concrete findings and score quality with a pilot before full GRPO.

```bash
bash train_maestro_8b/run/pipeline.sh audit-context
bash train_maestro_8b/run/pipeline.sh pilot
bash train_maestro_8b/run/pipeline.sh audit-judge
```
Audit-context requires no API/model loading. It reports actual serialized request sizes excluding candidate, typed issue family counts, unlocalized concerns, and issues with/without explicit witnesses. Counts are issue records, not distinct injected faults or recall estimates. API usage is measured separately.
