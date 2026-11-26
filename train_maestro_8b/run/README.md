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

After Stage1 exits, start dedicated vLLM rollout GPU in a separate terminal:

    bash train_maestro_8b/run/pipeline.sh plan-gpus
    bash train_maestro_8b/run/pipeline.sh serve-vllm

In the training terminal, export DASHSCOPE_API_KEY securely, then:

    DA_PILOT_NEW_TOKENS=4096 bash train_maestro_8b/run/pipeline.sh stage2

This checks the Stage1 adapter and shares its Scene split. Warm-start runs use workspace/maestro_8b/stage2_evidence and stage2-evidence-global-v2-untrusted-{pilot,grpo} checkpoints, isolated from pure GRPO. Stage2's underlying native TRL implementation is unchanged. The all command runs both stages sequentially, but the external vLLM server must be available for Stage2; for limited GPU memory use the separate commands above.

## Pure GRPO control (no warm-start)

    unset STAGE1_BELIEF_ADAPTER
    bash train_maestro_8b/run/pipeline.sh prepare-grpo
    bash train_maestro_8b/run/pipeline.sh preflight
    bash train_maestro_8b/run/pipeline.sh judge
    DA_PILOT_NEW_TOKENS=4096 bash train_maestro_8b/run/pipeline.sh pilot
    bash train_maestro_8b/run/pipeline.sh grpo

Default: BF16 LoRA rank 32 alpha 64, 8 generations per prompt, DAPO loss, KL 0.01, DeepSeek v4.1 Flash Judge. See policy/grpo_config.yaml for GPU placement and batch settings. Don't resume checkpoints across different initialization or reward objectives. Pilot must produce valid actions and nonzero within-group reward variance before full training.

The v2 Judge uses fresh default cache/checkpoint names. Existing unified exports and Scene split maps can be reused. Do not resume a v1 optimizer or use its cache. Review evidence findings, severity, uncapped reward and group variance in reward_diagnostics.jsonl before full training.

Inspect actual pilot rewards (including valid-only variance, per-dimension scores and severity/cap counts):

    bash train_maestro_8b/run/pipeline.sh audit-pilot
    python -m train_maestro_8b.data.audit_rewards --input /path/to/checkpoint

Stage2 is Untrusted-only in every split (prepared schema v3). Existing mixed-source data must be rebuilt once (`SKIP_COMPLETED=0 bash train_maestro_8b/run/pipeline.sh prepare-grpo`). The original unified export and Stage1 data are unchanged. The default 4-GPU setup uses GPU 0 for vLLM and GPUs 1–3 for DDP, per-device batch 1, accumulation 8, K=8, 24 completions and 3 prompts per optimizer step. Pilot and full checkpoints use `stage2-global-v2-untrusted-{pilot,grpo}` to isolate old mixed-source runs.
