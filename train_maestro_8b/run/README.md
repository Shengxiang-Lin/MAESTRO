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

This checks the Stage1 adapter and shares its Scene split. Warm-start runs use workspace/maestro_8b/stage2_evidence and stage2-evidence-global-v5-untrusted-{pilot,grpo} checkpoints, isolated from pure GRPO. Stage2's underlying native TRL implementation is unchanged. The all command runs both stages sequentially; the rollout server is started only after Stage1 has finished.

## Pure GRPO control (no warm-start)

    unset STAGE1_BELIEF_ADAPTER
    bash train_maestro_8b/run/pipeline.sh prepare-grpo
    bash train_maestro_8b/run/pipeline.sh grpo

Optional diagnostics: `preflight` checks inputs and starts/reuses vLLM without training; `judge` probes the API; `pilot` runs a small training test and automatically ensures vLLM. No separate terminal is required.

Default: BF16 LoRA rank 32 alpha 64, 8 generations per prompt, DAPO loss, KL 0.01, DeepSeek v4.1 Flash Judge. See policy/grpo_config.yaml for GPU placement and batch settings. Don't resume checkpoints across different initialization or reward objectives. Pilot must produce valid actions and nonzero within-group reward variance before full training.

The v5 Judge uses fresh default cache/checkpoint names. Existing unified exports and Scene split maps can be reused. Do not resume a v1/v2/v3/v4 optimizer or use its cache. Review evidence findings, severity, uncapped reward and group variance in reward_diagnostics.jsonl before full training.

Inspect actual pilot rewards (including valid-only variance, per-dimension scores and severity/cap counts):

    bash train_maestro_8b/run/pipeline.sh audit-pilot
    python -m train_maestro_8b.data.audit_rewards --input /path/to/checkpoint

Stage2 is Untrusted-only in every split (prepared schema v3). Existing mixed-source data must be rebuilt once (`SKIP_COMPLETED=0 bash train_maestro_8b/run/pipeline.sh prepare-grpo`). The original unified export and Stage1 data are unchanged. The checked-in topology uses GPU 0 for vLLM and GPU 1 for DDP; change distributed.train_gpus to 2 or 3 for three/four cards. Per-device batch 1, accumulation 8, K=8. Pilot and full checkpoints use `stage2-global-v5-untrusted-{pilot,grpo}` to isolate old mixed-source runs.

## Managed rollout server

`grpo` and `pilot` automatically run preflight, launch vLLM on the configured rollout GPU if needed, wait for HTTP health, then start DDP. `preflight` alone only checks and starts the service. A managed service remains running for subsequent commands; stop it with `bash train_maestro_8b/run/pipeline.sh stop-vllm` before freeing the GPU or changing model/config. Logs: `$RUN_ROOT/rollout_service/vllm.log`; startup timeout: `GRPO_VLLM_STARTUP_TIMEOUT` (600 seconds by default). If startup fails the trainer does not start. A foreign process on the port is never killed or implicitly reused. For manual foreground debugging, use `serve-vllm` in another terminal and `GRPO_AUTO_SERVE=0` for preflight/pilot/grpo. Do not run multiple training jobs concurrently against one rollout server.

### FlashInfer compatibility

On Python runtimes where `array.array[int]` is unsupported, both managed and manual vLLM startup apply a narrowly scoped, idempotent repair to the known `_fd_ancillary` return annotation in the installed `flashinfer/comm/fd_exchange.py`, if that exact eager annotation is present. The original is saved beside it as `fd_exchange.py.bak`. Upstream-fixed versions, postponed annotations and dry runs are left untouched. No package upgrades, CUDA changes or communication-kernel modifications are performed. If necessary, restore the backup after stopping the server (or reinstall the original FlashInfer build). Use the same activated Python environment for the launcher and vLLM.

## Configuration precedence

`policy/grpo_config.yaml` owns Stage2 hyperparameter defaults (including epochs=1 and Judge workers=8). `DA_GRPO_CONFIG` selects a custom YAML. Only intentional overrides in `run/config.env` or exported variables such as `GRPO_EPOCHS=2` override it, with exported values winning. Direct Python CLI options override YAML only when supplied. `MODEL`, `DA_DATA`, and `DA_GRPO_CKPT` can override YAML paths; an explicit `RUN_ROOT` relocates default pipeline data/checkpoints. Pilot-only step/row/token overrides and operational settings remain in the shell. Preflight receives the same arguments as the actual trainer, including pilot overrides. `plan-gpus` reflects effective generation/microbatch/accumulation settings. To verify epochs without training: `bash train_maestro_8b/run/pipeline.sh preflight`.

## Global Judge v5 compact evaluation input and usage

The student prompt, reference Macro dependencies and semantic operator constraints, delivered claims and their relations, final answer, scoring dimensions, severity caps and independent per-candidate requests stay unchanged. Judge-only reference World rows are now selected deterministically before candidate generation:
- Browse or unknown access modes keep all rows; malformed or unsupported keyed schemas keep all rows.
- Keyed lookup sources retain every row for a key grounded in the actual visible prompt, observed claim values/scope/subject, explicit goal identifiers or directly cited fact/observation/origin IDs. Same-key alternatives are never truncated.
- Active or previously reported keyed sources with no matching grounded key, and unresolved explicit goal keys, retain all rows.
- Unreported inactive keyed sources without a visible key retain their source entry, schema/access policy and provenance semantics, but defer raw rows. This is partial reference coverage, not a claim that omitted records do not exist or cannot be retrieved. The Judge must evaluate alternative valid lookups from their visible prerequisites, not punish missing evaluator data.
- Remove heuristic priority and generated evidence-unit IDs from Judge goals; preserve actual constraints and opportunities. Remove repeated per-source visibility reminders and identical catalog metadata. Uniform source values use one shared column schema where smaller. The existing reversible v3 table/ID encoding is applied to the projected context, not the full World.

The complete World remains local. The v4 reference selection is intentionally selective (not globally lossless); same-group candidates share exactly one reference scope. v5 keeps that selection and adds a Judge-only visible-prompt projection matched against the exact frozen O1 renderer (fallback to full text for unknown/ambiguous templates). Preserve the question, initial inputs, source paths, model prices/aliases, attempt budget and complete raw history, including Result, Summary and trace text. Compact the tool schemas without dropping constraints; replace the static Main tutorial and JSON examples with concise constraints. The graph drops only recognized acquisition bookkeeping and exact duplicate fields, preserves all operator IDs, inputs, predicates, aggregation and tool-step ordering, and optionally uses column tables. Reconstructible observation IDs are represented by explicit rules. Shorten the Judge rubric while retaining all dimensions, issue families and caps. Compare score quality against v4 before full training, especially recovery, alternatives, completion and unresolved conflicts. Use a fresh v5 cache and checkpoint; do not resume v4 or older optimizers. Existing prepared Parquet remains reusable.

Run:
```bash
bash train_maestro_8b/run/pipeline.sh audit-context
bash train_maestro_8b/run/pipeline.sh pilot
bash train_maestro_8b/run/pipeline.sh audit-judge
```
The first command requires installed dependencies but neither loads model weights nor launches vLLM/API. It prints full v2 raw, reconstructed v3/v4 wire, v5 wire sizes, raw/compact visible prompt sizes, rubric sizes, complete serialized Judge request content size excluding candidate, module breakdown and reference-row/scope counts. Actual API token usage and latency are recorded per uncached HTTP attempt, including retries, in rank-specific `*.usage.jsonl` files and aggregated by audit-judge. No provider token count is inferred from character counts; missing usage is null.
