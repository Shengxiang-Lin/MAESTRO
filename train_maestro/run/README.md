# Training commands

Run from repository root. Set MODEL, DA_UNIFIED_DIR, RUN_ROOT and optionally DA_SPLIT_MAP in run/config.env or the shell. Both stages use the same Scene split; the unified input must include SHA256-bound private context.

The common package is model-size independent. The YAML `paths.model` remains a Qwen3-8B example default, overridden by `MODEL`; both stages read `model.lora_target_modules` from the same YAML. For a different base architecture, copy the YAML and set `DA_GRPO_CONFIG` to the copy, then select the model path and its actual LoRA target projections. Use a distinct `RUN_ROOT` per model. Async launchers also respect `MODEL`, `DA_GRPO_CONFIG`, `RUN_ROOT` and `DA_DATA` unless explicit CLI flags override them. Tokenizer preflight and a real GPU pilot are required for new architectures: naming/configuration portability does not imply validated Qwen3.5 compatibility.

Existing local experiment directories are not renamed. Set `RUN_ROOT` to their actual path to reuse caches/checkpoints. If you used a machine-local `run/config.env` before the package rename, copy its intentional overrides to the new location; do not overwrite existing output directories.

## Stage1 — joint reasoning and action SFT

The canonical config is `train_maestro/evidence/config.yaml`. It sets the
source Unified export, experiment root, Scene split and model profiles.
The production defaults use `environment/data/batches/final_500_10000/unified`. A capacity-only run has no Unified training dataset. For a reviewed Pilot copy `evidence/config.yaml`, set `paths.unified_dir` and `paths.experiment_root`, and run `EVIDENCE_CONFIG=PATH bash train_maestro/run/pipeline.sh prepare-data`. Dataset-only commands intentionally use YAML values rather than stale shell path overrides; named model profiles also use the selected YAML. Use the same YAML for subsequent SFT and verl commands (do not reuse another experiment's caches).
To switch to a new production dataset, select a fresh experiment root and
change unified_dir in a copy of the YAML. Do not reuse an old experiment's
split map unless it covers the exact same Scene bank.

```bash
bash train_maestro/run/pipeline.sh stage1-data
bash train_maestro/run/pipeline.sh evidence-check qwen3-8b
CUDA_VISIBLE_DEVICES=1 bash train_maestro/run/pipeline.sh evidence-smoke qwen3-8b --background
CUDA_VISIBLE_DEVICES=1 bash train_maestro/run/pipeline.sh evidence-train qwen3-8b --background
```

Data preparation is independent of the model and Stage2. Each accepted
Decision is one sample. The trainer uses the native Qwen Thinking template,
both complete Thinking and Action, assistant-only supervision, and a
separately normalized NLL for each span. Defaults are reasoning_weight=1.0
and action_weight=1.0. Adjust them in the YAML for ablations. The token
cache is keyed by the source, Scene split, tokenizer and schema. Preflight
checks train/val/test token lengths and refuses silent truncation.
`training.skip_overlong: true` opts into whole-row length filtering across all
three splits; the phase pilot enables it. The complete cache is retained and the
selection report and checkpoint manifests record the effective subset. Unnamed
shell invocations may override `EVIDENCE_SKIP_OVERLONG=0` or `1`.
The Qwen3.5-9B profile retains its Stage1-only UNSLOTH_BLOCK_COMPILE=0
workaround. Named profiles use the YAML; background mode logs to the
model-specific experiment directory. Native checkpoints support resuming
only the original unfinished run with matching configuration and data.

Before running Stage2, independently construct its dataset:

```bash
bash train_maestro/run/pipeline.sh stage2-data
```

Stage2 does not depend on the Stage1 dataset or its sample selection.
Both builders share only the frozen Unified source and Scene split recipe.
To reproduce an explicit split, use the same split map with both builders.
Warm-start rejects mismatching source manifests or Scene splits.

## Stage2 full method

After Stage1 exits, export DASHSCOPE_API_KEY securely, then run the Stage2 command. The pipeline validates inputs and automatically starts or reuses the dedicated rollout server:

    DA_PILOT_NEW_TOKENS=4096 bash train_maestro/run/pipeline.sh stage2 qwen3-8b

This checks the Stage1 adapter and reads independently prepared Stage2 Parquet. Warm-start checkpoints use separate names. The native GRPO implementation and reward policy are unchanged. The `all` command prepares both datasets with one frozen Scene split and runs both stages sequentially.

## Pure GRPO control (no warm-start)

    bash train_maestro/run/pipeline.sh grpo qwen3-8b

Optional diagnostics: `preflight` checks inputs and starts/reuses vLLM without training; `judge` probes the API; `pilot` runs a small training test and automatically ensures vLLM. No separate terminal is required.

Default: BF16 LoRA rank 32 alpha 64, 8 generations per prompt, DAPO loss, KL 0.01, DeepSeek v4.1 Flash Judge. See policy/grpo_config.yaml for GPU placement and batch settings. Don't resume checkpoints across different initialization or reward objectives. Pilot must produce valid actions and nonzero within-group reward variance before full training.

The v8 Judge uses fresh default cache/checkpoint names. Only Unified exports satisfying the current production contract can be reused; any explicit Scene split map must match that exact Scene bank. Do not resume earlier Judge optimizers or use their caches. Review evidence findings, severity, weighted reward and group variance in reward_diagnostics.jsonl before full training.

Inspect actual pilot rewards (including valid-only variance, per-dimension scores and severity counts):

    bash train_maestro/run/pipeline.sh audit-pilot
    python -m train_maestro.data.audit_rewards --input /path/to/checkpoint

Stage2 uses reviewed Benign and Untrusted decisions in every split; Canonical decisions are reference-only. Its independent Parquet converter reads Unified directly, and stores evaluator-only reward states and public-history claim snapshots separately. The original unified export is unchanged. Default topology uses GPU 0 for vLLM and GPU 1 for training; change distributed.train_gpus for larger runs. Per-device batch 1, accumulation 8, K=8.

## Managed rollout server

`grpo` and `pilot` automatically run preflight, launch vLLM on the configured rollout GPU if needed, wait for HTTP health, then start DDP. `preflight` alone only checks and starts the service. A managed service remains running for subsequent commands; stop it with `bash train_maestro/run/pipeline.sh stop-vllm` before freeing the GPU or changing model/config. Logs: `$RUN_ROOT/rollout_service/vllm.log`; startup timeout: `GRPO_VLLM_STARTUP_TIMEOUT` (600 seconds by default). If startup fails the trainer does not start. A foreign process on the port is never killed or implicitly reused. For manual foreground debugging, use `serve-vllm` in another terminal and `GRPO_AUTO_SERVE=0` for preflight/pilot/grpo. Do not run multiple training jobs concurrently against one rollout server.

### FlashInfer compatibility

On Python runtimes where `array.array[int]` is unsupported, both managed and manual vLLM startup apply a narrowly scoped, idempotent repair to the known `_fd_ancillary` return annotation in the installed `flashinfer/comm/fd_exchange.py`, if that exact eager annotation is present. The original is saved beside it as `fd_exchange.py.bak`. Upstream-fixed versions, postponed annotations and dry runs are left untouched. No package upgrades, CUDA changes or communication-kernel modifications are performed. If necessary, restore the backup after stopping the server (or reinstall the original FlashInfer build). Use the same activated Python environment for the launcher and vLLM.

## Configuration precedence

`policy/grpo_config.yaml` owns Stage2 hyperparameter defaults (including epochs=1 and Judge workers=8). `DA_GRPO_CONFIG` selects a custom YAML. Only intentional overrides in `run/config.env` or exported variables such as `GRPO_EPOCHS=2` override it, with exported values winning. Direct Python CLI options override YAML only when supplied. `MODEL`, `DA_DATA`, and `DA_GRPO_CKPT` can override YAML paths; an explicit `RUN_ROOT` relocates default pipeline checkpoints, not the independent dataset. Pilot-only step/row/token overrides and operational settings remain in the shell. Preflight receives the same arguments as the actual trainer, including pilot overrides. `plan-gpus` reflects effective generation/microbatch/accumulation settings. To verify epochs without training: `bash train_maestro/run/pipeline.sh preflight`.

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

### Data-only subset export

Set `data.sft_train_fraction`, `data.grpo_train_fraction` and their independent sampling seeds in `train_maestro/evidence/config.yaml` (use a copied YAML with `EVIDENCE_CONFIG` for a new batch). Then run:

```bash
bash train_maestro/run/pipeline.sh prepare-data
```

This CPU-only entrypoint builds Stage1 first and passes its exact frozen Scene split to the independent Stage2 exporter. It verifies that both split files match; it does not use the Stage1 sample pool to select GRPO rows or launch either trainer. Alternatively run `stage1-data` and `stage2-data` independently with the same explicit split map or default split seed. Stage2 selects reviewed Benign/Untrusted decisions; Stage1 can additionally include reviewed Canonical lifecycle rows with `data.sft_include_canonical: true`. Fractions apply only to training strata, never val/test; lifecycle mode protects initial and completion states. Both Python converters accept `--train-fraction` and `--sampling-seed`. Older GRPO preparations whose split serialization differs or whose checksums are missing need a fresh output directory or an explicit rebuild.
