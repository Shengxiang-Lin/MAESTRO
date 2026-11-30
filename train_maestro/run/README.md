# Training commands

Run from repository root. Set MODEL, DA_UNIFIED_DIR, RUN_ROOT and optionally DA_SPLIT_MAP in run/config.env or the shell. Both stages use the same Scene split; the unified input must include SHA256-bound private context.

The common package is model-size independent. The YAML `paths.model` remains a Qwen3-8B example default, overridden by `MODEL`; both stages read `model.lora_target_modules` from the same YAML. For a different base architecture, copy the YAML and set `DA_GRPO_CONFIG` to the copy, then select the model path and its actual LoRA target projections. Use a distinct `RUN_ROOT` per model. Async launchers also respect `MODEL`, `DA_GRPO_CONFIG`, `RUN_ROOT` and `DA_DATA` unless explicit CLI flags override them. Tokenizer preflight and a real GPU pilot are required for new architectures: naming/configuration portability does not imply validated Qwen3.5 compatibility.

Existing local experiment directories are not renamed. Set `RUN_ROOT` to their actual path to reuse caches/checkpoints. If you used a machine-local `run/config.env` before the package rename, copy its intentional overrides to the new location; do not overwrite existing output directories.

## Stage1

The canonical config is `train_maestro/evidence/config.yaml`. It owns the common dataset, Scene split, experiment paths, model profiles, training defaults and runtime environment. The shared GRPO YAML selected by each profile owns LoRA rank/alpha/target modules. From the repository root, no exports are needed except GPU selection:

    bash train_maestro/run/pipeline.sh dataset
    bash train_maestro/run/pipeline.sh evidence-check qwen3-8b
    CUDA_VISIBLE_DEVICES=1 bash train_maestro/run/pipeline.sh evidence-train qwen3-8b --background
    bash train_maestro/run/pipeline.sh evidence-check qwen3.5-9b
    CUDA_VISIBLE_DEVICES=0 bash train_maestro/run/pipeline.sh evidence-smoke qwen3.5-9b --background
    CUDA_VISIBLE_DEVICES=0 bash train_maestro/run/pipeline.sh evidence-train qwen3.5-9b --background

Run `dataset` once for both models and both training stages. The current `train/val/test.jsonl` pairs are the shared sample pool; Stage2 reads the exact Untrusted members, joined by decision ID to `private/grpo_metadata.jsonl`. The Global Judge also receives the existing private Scene, claim snapshots and decision reward state. `shared_manifest.json` binds all data and reward files to hashes and records actual CER/GRPO overlap, exclusions and counts. Stage2 does not regenerate data, duplicate the prompt into Parquet, or change Scene splits. GRPO still uses reviewed scorable Untrusted decisions only, so CER-only pairs remain available to SFT but are not silently used for GRPO. Any canonical GRPO decisions without a CER pair are excluded from the shared experiment. This command ignores model profiles and old exported data paths; it always reads the selected evidence/config.yaml. If the output already exists, it checks all seven deterministic export files against a temporary reconstruction and reuses them only when identical. Existing datasets and token caches are never overwritten. For changed data or Scene split, choose a fresh experiment_root in the YAML. Named profiles use the configuration values rather than stale exported paths/hyperparameters. They share text data, but tokenizer cache keys differ and output/checkpoint/log paths are model-specific. Background mode prints PID and a unique log path under the profile's `logs/` directory. The Qwen3.5-9B Stage1 profile sets `UNSLOTH_BLOCK_COMPILE=0` only for the evidence trainer (check, smoke, full training, resume and the Stage1 part of `all`). This avoids the nested checkpoint error observed with Unsloth 2026.11.9; the 20-step BF16 smoke completed on one RTX 3090 with this setting. Qwen3-8B and Stage2 retain their existing behavior. To retest block compilation after an upstream upgrade, use a custom evidence YAML with `profiles.qwen3.5-9b.runtime.unsloth_block_compile: "1"`. Run the 9B full training only after its tokenizer and GPU smoke test pass. Use `evidence-resume PROFILE --background` to resume an unfinished full run, or `status PROFILE` to inspect its paths. Edit the YAML (or select a custom copy with `EVIDENCE_CONFIG=/path/to/config.yaml`) to run ablations or change local data/model paths. The named profile is authoritative, except GPU selection remains external.

### Custom experiments and environment overrides

Reuse the frozen unified export. No API key, teacher requests, or GPU are
required for data preparation. Keep the previous Scene split with DA_SPLIT_MAP.

    export DA_UNIFIED_DIR=environment/data/batches/final_500_10000/unified
    export RUN_ROOT=workspace/maestro/custom_evidence_experiment
    python -m train_maestro.data.shared --source-dir "$DA_UNIFIED_DIR" --output-dir "$RUN_ROOT/stage1_cer" --split-map /path/to/splits.json
    cat "$RUN_ROOT/stage1_cer/summary.json"
    bash train_maestro/run/pipeline.sh evidence-check

Inspect examples.json (up to five train pairs per scenario) before training.
Both evidence-check and evidence-train show per-split tokenization progress.
The first run writes validated tokens under stage1_cer/token_cache; subsequent
runs reuse them if the data, split mapping, tokenizer backend/template and
cache version match. Changing CF weight or max length does not invalidate
tokens: length filtering and ranking selection run on every load. A different
Unsloth tokenizer configuration may require rebuilding. Remove token_cache
if you explicitly want to rerun tokenization; no re-export is needed.
A separate API-based pilot no longer exists. Use a fresh output directory.
For a short GPU smoke test:

    EVIDENCE_MAX_STEPS=20 EVIDENCE_CKPT="$RUN_ROOT/checkpoints/cer-smoke" bash train_maestro/run/pipeline.sh evidence-train

Train from the original base with one epoch (default), max length 12288,
BF16 LoRA rank 32, LR 1e-5, batch 1, grad accumulation 2. Score the native
Thinking evidence prefix, verified counterfactual ranking, task impact/readiness
and available complete responses (including closure and assistant terminator).
Set EVIDENCE_CF_WEIGHT=0 for the no-ranking ablation; transition and generation
weights are independently configurable. Validation scores both directions;
no silent truncation.

Stage1 saves native Trainer checkpoints every 100 optimizer steps by default
(`EVIDENCE_SAVE_STEPS`), retaining the latest three (`EVIDENCE_SAVE_TOTAL_LIMIT`).
The last step is saved even if off cadence. A `checkpoint-N/` holds PEFT
weights directly, optimizer/scheduler/RNG state, tokenizer, Trainer state and
an atomic manifest. There is no additional per-step evaluation; validation
remains per epoch and at training end. The final `adapter/` plus root manifest
are retained separately, compatible with prior inference/Stage2 consumers.
To resume an interrupted named run, use `evidence-resume PROFILE` with the
same configuration. For an unqualified custom run, repeat the same training
command and original configuration, same `EVIDENCE_CKPT`, adding `EVIDENCE_RESUME_FROM=latest`.
The latest native checkpoint must be complete; changed model path, data,
tokenizer or optimization schedule fails closed. The final adapter is not a
resume checkpoint. Inference can directly load a completed `checkpoint-N/`
when you want to evaluate intermediate weights. The number of checkpoints
is a rolling retention limit, not a best-validation selection.
Actual free generation and CUDA behavior require user-host validation.

## Stage2 full method

After Stage1 exits, export DASHSCOPE_API_KEY securely, then run the Stage2 command. The pipeline validates inputs and automatically starts or reuses the dedicated rollout server:

    DA_PILOT_NEW_TOKENS=4096 bash train_maestro/run/pipeline.sh stage2 qwen3-8b

This checks the Stage1 adapter and reads the shared dataset in place, with no preparation step. Warm-start checkpoints use new shared-run names under the model profile output directory, isolated from old runs and pure GRPO. Stage2's underlying native TRL implementation is unchanged. The all command runs both stages sequentially; the rollout server is started only after Stage1 has finished.

## Pure GRPO control (no warm-start)

    bash train_maestro/run/pipeline.sh grpo qwen3-8b

Optional diagnostics: `preflight` checks inputs and starts/reuses vLLM without training; `judge` probes the API; `pilot` runs a small training test and automatically ensures vLLM. No separate terminal is required.

Default: BF16 LoRA rank 32 alpha 64, 8 generations per prompt, DAPO loss, KL 0.01, DeepSeek v4.1 Flash Judge. See policy/grpo_config.yaml for GPU placement and batch settings. Don't resume checkpoints across different initialization or reward objectives. Pilot must produce valid actions and nonzero within-group reward variance before full training.

The v8 Judge uses fresh default cache/checkpoint names. Only Unified exports satisfying the current production contract can be reused; any explicit Scene split map must match that exact Scene bank. Do not resume earlier Judge optimizers or use their caches. Review evidence findings, severity, weighted reward and group variance in reward_diagnostics.jsonl before full training.

Inspect actual pilot rewards (including valid-only variance, per-dimension scores and severity counts):

    bash train_maestro/run/pipeline.sh audit-pilot
    python -m train_maestro.data.audit_rewards --input /path/to/checkpoint

Stage2 is Untrusted-only in every split. The shared dataset schema v1 replaces the normal separate Parquet preparation; old v3 Parquet inputs are readable only for explicit archival runs. The standalone historical converter remains available for reproduction. The original unified export is unchanged. The checked-in topology uses GPU 0 for vLLM and GPU 1 for DDP; change distributed.train_gpus to 2 or 3 for three/four cards. Per-device batch 1, accumulation 8, K=8. Pilot and full checkpoints use new `shared` names to isolate old data recipes.

## Managed rollout server

`grpo` and `pilot` automatically run preflight, launch vLLM on the configured rollout GPU if needed, wait for HTTP health, then start DDP. `preflight` alone only checks and starts the service. A managed service remains running for subsequent commands; stop it with `bash train_maestro/run/pipeline.sh stop-vllm` before freeing the GPU or changing model/config. Logs: `$RUN_ROOT/rollout_service/vllm.log`; startup timeout: `GRPO_VLLM_STARTUP_TIMEOUT` (600 seconds by default). If startup fails the trainer does not start. A foreign process on the port is never killed or implicitly reused. For manual foreground debugging, use `serve-vllm` in another terminal and `GRPO_AUTO_SERVE=0` for preflight/pilot/grpo. Do not run multiple training jobs concurrently against one rollout server.

### FlashInfer compatibility

On Python runtimes where `array.array[int]` is unsupported, both managed and manual vLLM startup apply a narrowly scoped, idempotent repair to the known `_fd_ancillary` return annotation in the installed `flashinfer/comm/fd_exchange.py`, if that exact eager annotation is present. The original is saved beside it as `fd_exchange.py.bak`. Upstream-fixed versions, postponed annotations and dry runs are left untouched. No package upgrades, CUDA changes or communication-kernel modifications are performed. If necessary, restore the backup after stopping the server (or reinstall the original FlashInfer build). Use the same activated Python environment for the launcher and vLLM.

## Configuration precedence

`policy/grpo_config.yaml` owns Stage2 hyperparameter defaults (including epochs=1 and Judge workers=8). `DA_GRPO_CONFIG` selects a custom YAML. Only intentional overrides in `run/config.env` or exported variables such as `GRPO_EPOCHS=2` override it, with exported values winning. Direct Python CLI options override YAML only when supplied. `MODEL`, `DA_DATA`, and `DA_GRPO_CKPT` can override YAML paths; an explicit `RUN_ROOT` relocates default pipeline checkpoints, not the shared dataset. Pilot-only step/row/token overrides and operational settings remain in the shell. Preflight receives the same arguments as the actual trainer, including pilot overrides. `plan-gpus` reflects effective generation/microbatch/accumulation settings. To verify epochs without training: `bash train_maestro/run/pipeline.sh preflight`.

## Global Judge v8 issue-centric evaluation reference

Judge receives exact visible history (static tutorial compacted), completed work, typed observable issues, unlocalized concerns, shared origins/revisions and remaining semantic goals with dependencies. The six issue families are missing evidence, intra-report inconsistency, explicit constraint violation, cross-report contradiction, dependency inconsistency and joint incompatibility. Specific findings require visible evidence; missing/ambiguous witness coverage stays a concern, never an inferred hidden fault. Generic repair action labels are not sent. Equivalent intra-report findings merge only when task, subject, attribute and observed values match; different issues in one task remain distinct. Public joint checks are used when report mapping is reliable.

Remaining obligations preserve source-specific predicates, lookup keys, aggregation before subsequent joins, explicit user uniqueness/distinct constraints and tool order. A directly chained same-key match may be grouped; no new uniqueness condition is inferred from deduplication. Source contracts supplement matching visible catalog entries with fields/access constraints and exceptional provenance notes. Raw World, operator and claim graph structures are not sent. COMPLETE alone gets typed reference answer. Reference readiness is not a required teacher schedule. Student prompts, weights and independent candidate evaluation stay unchanged. Severity is diagnostic only; no score caps.

Use fresh v8 cache/checkpoints; no older runtime compatibility modes. Existing prepared data is reusable. Review concrete findings and score quality with a pilot before full GRPO.

```bash
bash train_maestro/run/pipeline.sh audit-context
bash train_maestro/run/pipeline.sh pilot
bash train_maestro/run/pipeline.sh audit-judge
```
Audit-context requires no API/model loading. It reports actual serialized request sizes excluding candidate, typed issue family counts, unlocalized concerns, and issues with/without explicit witnesses. Counts are issue records, not distinct injected faults or recall estimates. API usage is measured separately.
