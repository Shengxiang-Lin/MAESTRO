#!/usr/bin/env bash
# MAESTRO: Claim evidence learning followed by Global GRPO.
set -Eeuo pipefail

RUN_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$RUN_DIR/../.." && pwd)"
if [[ -f "$RUN_DIR/config.env" ]]; then source "$RUN_DIR/config.env"; fi
cd "$ROOT"

# Disable optional Unsloth telemetry for both training stages.
export UNSLOTH_DISABLE_STATISTICS="${UNSLOTH_DISABLE_STATISTICS:-1}"

MODEL="${MODEL:-$ROOT/base_models/Qwen3-8B}"
RUN_ROOT="${RUN_ROOT:-$ROOT/workspace/maestro_8b}"
[[ "${STAGE2_TRAINER:-da}" == "da" ]] || { echo "Legacy RiskKV route retired" >&2; exit 1; }
STAGE2_TRAINER=da
[[ "${DA_REWARD_MODE:-global}" == "global" ]] || { echo "Legacy reward modes retired; use the global v2 Judge" >&2; exit 1; }
DA_REWARD_MODE=global
DA_GRPO_CONFIG="${DA_GRPO_CONFIG:-$ROOT/train_maestro_8b/policy/grpo_config.yaml}"
DA_MICRO_BATCH="${DA_MICRO_BATCH:-}"
DA_GRAD_ACCUM="${DA_GRAD_ACCUM:-}"
DA_DATA="${DA_DATA:-$RUN_ROOT/stage2_da}"
DA_UNIFIED_DIR="${DA_UNIFIED_DIR:-$ROOT/environment/data/unified}"
DA_INCLUDE_FALLBACK="${DA_INCLUDE_FALLBACK:-0}"
DA_SPLIT_SEED="${DA_SPLIT_SEED:-17}"
DA_SPLIT_MAP="${DA_SPLIT_MAP:-}"
DA_GRPO_CKPT="${DA_GRPO_CKPT:-$RUN_ROOT/checkpoints/stage2-${DA_REWARD_MODE}-v2-untrusted-grpo}"
DA_PILOT_CKPT="${DA_PILOT_CKPT:-$RUN_ROOT/checkpoints/stage2-${DA_REWARD_MODE}-v2-untrusted-pilot}"
DA_PILOT_STEPS="${DA_PILOT_STEPS:-3}"
DA_PILOT_ROWS="${DA_PILOT_ROWS:-16}"
DA_PILOT_NEW_TOKENS="${DA_PILOT_NEW_TOKENS:-4096}"
BELIEF_DATA="${BELIEF_DATA:-$RUN_ROOT/stage1_evidence}"
BELIEF_CKPT="${BELIEF_CKPT:-$RUN_ROOT/checkpoints/stage1-evidence}"
BELIEF_MAX_LENGTH="${BELIEF_MAX_LENGTH:-12288}"
BELIEF_ATTN_BACKEND="${BELIEF_ATTN_BACKEND:-sdpa}"
BELIEF_EPOCHS="${BELIEF_EPOCHS:-1}"
BELIEF_MAX_STEPS="${BELIEF_MAX_STEPS:--1}"
BELIEF_GRAD_ACCUM="${BELIEF_GRAD_ACCUM:-2}"
BELIEF_BATCH_SIZE="${BELIEF_BATCH_SIZE:-2}"
BELIEF_EVAL_BATCH_SIZE="${BELIEF_EVAL_BATCH_SIZE:-2}"
BELIEF_LR="${BELIEF_LR:-1e-5}"
BELIEF_HEAD_LR="${BELIEF_HEAD_LR:-2e-4}"
BELIEF_RELATION_WEIGHT="${BELIEF_RELATION_WEIGHT:-0.5}"
BELIEF_CF_WEIGHT="${BELIEF_CF_WEIGHT:-0.3}"
BELIEF_BACKGROUND_WEIGHT="${BELIEF_BACKGROUND_WEIGHT:-0.25}"
BELIEF_BF16_FULL="${BELIEF_BF16_FULL:-1}"
STAGE1_BELIEF_ADAPTER="${STAGE1_BELIEF_ADAPTER:-}"

GRPO_EPOCHS="${GRPO_EPOCHS:-3}"
GRPO_MAX_STEPS="${GRPO_MAX_STEPS:--1}"
GRPO_GENERATIONS="${GRPO_GENERATIONS:-8}"
GRPO_MAX_NEW_TOKENS="${GRPO_MAX_NEW_TOKENS:-4096}"
GRPO_MAX_PROMPT_TOKENS="${GRPO_MAX_PROMPT_TOKENS:-12288}"
GRPO_TEMPERATURE="${GRPO_TEMPERATURE:-1.0}"
GRPO_LR="${GRPO_LR:-5e-5}"
GRPO_WEIGHT_DECAY="${GRPO_WEIGHT_DECAY:-0.01}"
GRPO_OPTIM="${GRPO_OPTIM:-adamw_8bit}"
GRPO_MAX_GRAD_NORM="${GRPO_MAX_GRAD_NORM:-1.0}"
GRPO_LORA_RANK="${GRPO_LORA_RANK:-32}"
GRPO_LORA_ALPHA="${GRPO_LORA_ALPHA:-64}"
GRPO_LOGGING_STEPS="${GRPO_LOGGING_STEPS:-1}"
GRPO_SAVE_STEPS="${GRPO_SAVE_STEPS:-50}"
GRPO_JUDGE_REGISTRY="${GRPO_JUDGE_REGISTRY:-config/model_config.yaml}"
GRPO_JUDGE_MODEL="${GRPO_JUDGE_MODEL:-deepseek-v4.1-flash-1017}"
GRPO_JUDGE_API_KEY_ENV="${GRPO_JUDGE_API_KEY_ENV:-DASHSCOPE_API_KEY}"
GRPO_JUDGE_WORKERS="${GRPO_JUDGE_WORKERS:-4}"
GRPO_JUDGE_TIMEOUT="${GRPO_JUDGE_TIMEOUT:-90}"
GRPO_JUDGE_RETRIES="${GRPO_JUDGE_RETRIES:-2}"
GRPO_JUDGE_CACHE_JSONL="${GRPO_JUDGE_CACHE_JSONL:-$RUN_ROOT/judge_cache_${STAGE2_TRAINER}_${DA_REWARD_MODE}_v2.jsonl}"
GRPO_VLLM_MEMORY_UTILIZATION="${GRPO_VLLM_MEMORY_UTILIZATION:-0.70}"
GRPO_VLLM_STARTUP_TIMEOUT="${GRPO_VLLM_STARTUP_TIMEOUT:-600}"
GRPO_AUTO_SERVE="${GRPO_AUTO_SERVE:-1}"
GRPO_VLLM_STATE_DIR="${GRPO_VLLM_STATE_DIR:-$RUN_ROOT/rollout_service}"
SKIP_COMPLETED="${SKIP_COMPLETED:-1}"
GRPO_RESUME_FROM="${GRPO_RESUME_FROM:-}"

say() { printf '\n[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }
die() { echo "[ERROR] $*" >&2; exit 1; }
need() { [[ -s "$1" ]] || die "Missing/empty: $1"; }
need_model() { [[ -d "$MODEL" ]] || die "Set MODEL to an existing Qwen3-8B directory: $MODEL"; }


usage() {
  cat <<'EOF'
Usage: bash train_maestro_8b/run/pipeline.sh COMMAND
  belief-export  Frozen unified data -> paired Claim supervision
  belief-train   Train Qwen3 LoRA + evidence heads
  all            Stage1 export/train -> Stage2 preflight/pilot/GRPO (warm-start)
  stage2         Warm-start GRPO from existing Stage1 checkpoint
  prepare-grpo   Prepare Stage2 data
  serve-vllm     Start dedicated rollout server in foreground (manual mode)
  stop-vllm      Stop the automatically managed rollout server
  plan-gpus      Inspect Stage2 device placement
  preflight      Verify Stage2 inputs and ensure rollout server is ready
  judge          Probe reward Judge
  pilot          Stage2 smoke test
  grpo           Stage2 preflight + auto rollout server + GRPO (pure unless adapter set)
  audit-pilot    Inspect recent rewards
  status         Show checkpoints
Stage1: BELIEF_DATA, BELIEF_CKPT, BELIEF_MAX_LENGTH, BELIEF_LR,
        BELIEF_EPOCHS, BELIEF_MAX_STEPS, BELIEF_GRAD_ACCUM, BELIEF_ATTN_BACKEND,
        BELIEF_BATCH_SIZE, BELIEF_EVAL_BATCH_SIZE.
Both stages: MODEL, RUN_ROOT, DA_UNIFIED_DIR, DA_SPLIT_MAP, DA_SPLIT_SEED,
             GRPO_LORA_RANK, GRPO_LORA_ALPHA.
EOF
}
belief_export() {
  local extra=()
  [[ -n "$DA_SPLIT_MAP" ]] && extra+=(--split-map "$DA_SPLIT_MAP")
  # Rebuild explicitly to prevent stale labels from a different unified export.
  python -m train_maestro_8b.belief.data \
    --source-dir "$DA_UNIFIED_DIR" --output-dir "$BELIEF_DATA" \
    --seed "$DA_SPLIT_SEED" --overwrite "${extra[@]}"
}
belief_train() {
  need_model
  need "$BELIEF_DATA/train.jsonl"; need "$BELIEF_DATA/val.jsonl"
  local extra=()
  if [[ "$BELIEF_BF16_FULL" == "1" ]]; then extra+=(--bf16_full); else extra+=(--load_in_4bit); fi
  python -m train_maestro_8b.belief.train \
    --model "$MODEL" --train_file "$BELIEF_DATA/train.jsonl" \
    --val_file "$BELIEF_DATA/val.jsonl" --output_dir "$BELIEF_CKPT" \
    --max_length "$BELIEF_MAX_LENGTH" --attention_backend "$BELIEF_ATTN_BACKEND" \
    --epochs "$BELIEF_EPOCHS" --max_steps "$BELIEF_MAX_STEPS" \
    --batch_size "$BELIEF_BATCH_SIZE" --eval_batch_size "$BELIEF_EVAL_BATCH_SIZE" --grad_accum "$BELIEF_GRAD_ACCUM" \
    --lr "$BELIEF_LR" --head_lr "$BELIEF_HEAD_LR" \
    --lora_rank "$GRPO_LORA_RANK" --lora_alpha "$GRPO_LORA_ALPHA" \
    --relation_weight "$BELIEF_RELATION_WEIGHT" --cf_weight "$BELIEF_CF_WEIGHT" \
    --background_weight "$BELIEF_BACKGROUND_WEIGHT" "${extra[@]}"
}
prepare_grpo() {
    need "$DA_UNIFIED_DIR/manifest.json"
    need "$DA_UNIFIED_DIR/cases.jsonl"
    need "$DA_UNIFIED_DIR/decisions.jsonl"
    need "$DA_UNIFIED_DIR/private/decision_labels.jsonl"
    local extra=()
    [[ "$DA_INCLUDE_FALLBACK" == "1" ]] && extra+=(--include-fallback)
    [[ -n "$DA_SPLIT_MAP" ]] && extra+=(--split-map "$DA_SPLIT_MAP")
    if [[ "$SKIP_COMPLETED" == "1" ]]; then
      extra+=(--reuse-if-unchanged)
    else
      extra+=(--overwrite)
    fi
    say "Stage2 GRPO: canonical Environment dataset -> Scene-split method Parquet"
    python -m train_maestro_8b.data.prepare_grpo \
      --source-dir "$DA_UNIFIED_DIR" \
      --output-dir "$DA_DATA" \
      --reward-mode "$DA_REWARD_MODE" \
      --seed "$DA_SPLIT_SEED" \
      --tokenizer "$MODEL" \
      --max-prompt-tokens "$GRPO_MAX_PROMPT_TOKENS" \
      "${extra[@]}"
    need "$DA_DATA/train.parquet"
    [[ "$DA_REWARD_MODE" == "global" ]] && { need "$DA_DATA/private/scenes.jsonl"; need "$DA_DATA/private/claim_state_supervision.jsonl"; }
    need "$DA_DATA/val.parquet"
    need "$DA_DATA/test.parquet"
}
stage2_da_args=()
init_stage2_da_args() {
  stage2_da_args=(
    --config "$DA_GRPO_CONFIG"
    --model "$MODEL" --train_file "$DA_DATA/train.parquet"
    --max_length "$GRPO_MAX_PROMPT_TOKENS"
    --max_new_tokens "$GRPO_MAX_NEW_TOKENS"
    --num_generations "$GRPO_GENERATIONS"
    --vllm_memory_utilization "$GRPO_VLLM_MEMORY_UTILIZATION"
    --lr "$GRPO_LR" --weight_decay "$GRPO_WEIGHT_DECAY"
    --temperature "$GRPO_TEMPERATURE"
    --lora_rank "$GRPO_LORA_RANK" --lora_alpha "$GRPO_LORA_ALPHA"
    --optim "$GRPO_OPTIM"
    --max_grad_norm "$GRPO_MAX_GRAD_NORM"
    --judge_registry "$GRPO_JUDGE_REGISTRY"
    --judge_model "$GRPO_JUDGE_MODEL"
    --judge_api_key_env "$GRPO_JUDGE_API_KEY_ENV"
    --judge_workers "$GRPO_JUDGE_WORKERS"
    --decision_states "$DA_DATA/private/decision_reward_states.jsonl"
    --scenes_file "$DA_DATA/private/scenes.jsonl"
    --claim_states "$DA_DATA/private/claim_state_supervision.jsonl"
    --judge_timeout "$GRPO_JUDGE_TIMEOUT"
    --judge_retries "$GRPO_JUDGE_RETRIES"
    --judge_cache_jsonl "$GRPO_JUDGE_CACHE_JSONL"
    --logging_steps "$GRPO_LOGGING_STEPS"
    --save_steps "$GRPO_SAVE_STEPS"
  )
  # Optional CLI overrides must never make this initializer fail under
  # `set -e` when the final value is empty.
  if [[ -n "$STAGE1_BELIEF_ADAPTER" ]]; then
    stage2_da_args+=(--stage1_belief_adapter "$STAGE1_BELIEF_ADAPTER")
  fi
  if [[ -n "$DA_MICRO_BATCH" ]]; then
    stage2_da_args+=(--micro_batch_size "$DA_MICRO_BATCH")
  fi
  if [[ -n "$DA_GRAD_ACCUM" ]]; then
    stage2_da_args+=(--gradient_accumulation_steps "$DA_GRAD_ACCUM")
  fi
  return 0
}
stage2_da_launch() {
  stage2_da_preflight
  python -m train_maestro_8b.run.launch_grpo --role train \
    --config "$DA_GRPO_CONFIG" --model "$MODEL" -- "$@"
}
stage2_da_serve() {
  need_model
  python -m train_maestro_8b.run.launch_grpo --role serve \
    --config "$DA_GRPO_CONFIG" --model "$MODEL" \
    --gpu-memory-utilization "$GRPO_VLLM_MEMORY_UTILIZATION" --num-generations "$GRPO_GENERATIONS"
}
stage2_da_service() {
  python -m train_maestro_8b.run.launch_grpo --role "$1" \
    --config "$DA_GRPO_CONFIG" --model "$MODEL" \
    --state-dir "$GRPO_VLLM_STATE_DIR" --startup-timeout "$GRPO_VLLM_STARTUP_TIMEOUT" \
    --gpu-memory-utilization "$GRPO_VLLM_MEMORY_UTILIZATION" --num-generations "$GRPO_GENERATIONS"
}
stage2_da_preflight() {
  stage2_da_check
  case "$GRPO_AUTO_SERVE" in
    1) stage2_da_service ensure ;;
    0) stage2_da_service health ;;
    *) die "GRPO_AUTO_SERVE must be 0 or 1" ;;
  esac
}
stage2_da_plan() {
  python -m train_maestro_8b.run.launch_grpo --role serve \
    --config "$DA_GRPO_CONFIG" --model "$MODEL" --dry-run \
    --gpu-memory-utilization "$GRPO_VLLM_MEMORY_UTILIZATION" --num-generations "$GRPO_GENERATIONS"
  init_stage2_da_args
  python -m train_maestro_8b.run.launch_grpo --role train \
    --config "$DA_GRPO_CONFIG" --model "$MODEL" --dry-run -- "${stage2_da_args[@]}" \
    --output_dir "$DA_PILOT_CKPT" --max_steps "$DA_PILOT_STEPS"
}
stage2_da_check() {
  need_model; need "$DA_DATA/train.parquet"
  init_stage2_da_args
  python -m train_maestro_8b.policy.train da "${stage2_da_args[@]}" \
    --output_dir "$DA_GRPO_CKPT" --check
}
stage2_da_judge() {
  need "$DA_DATA/train.parquet"
  init_stage2_da_args
  python -m train_maestro_8b.policy.train da "${stage2_da_args[@]}" \
    --output_dir "$DA_GRPO_CKPT" --test_judge
}
stage2_da_pilot() {
  need_model; need "$DA_DATA/train.parquet"
  if [[ "$SKIP_COMPLETED" == "1" && -f "$DA_PILOT_CKPT/stage2_da_training.json" ]]; then
    say "Reusing completed Stage2 DA Pilot"; return
  fi
  if [[ -d "$DA_PILOT_CKPT" && -n "$(ls -A "$DA_PILOT_CKPT")" ]]; then
    die "Stage2 DA pilot output exists: $DA_PILOT_CKPT; choose fresh DA_PILOT_CKPT"
  fi
  init_stage2_da_args
  say "Stage2 native TRL Pilot: reward=$DA_REWARD_MODE; risk head OFF"
  stage2_da_launch "${stage2_da_args[@]}" \
    --output_dir "$DA_PILOT_CKPT" --max_steps "$DA_PILOT_STEPS" \
    --max_train_rows "$DA_PILOT_ROWS" --max_new_tokens "$DA_PILOT_NEW_TOKENS"
  python - "$DA_PILOT_CKPT" <<'PY'
import json,sys
from pathlib import Path
from collections import defaultdict
paths=sorted(Path(sys.argv[1]).glob("reward_diagnostics*.jsonl"))
if not paths: raise SystemExit("No Stage2 reward_diagnostics files; inspect all training ranks")
groups=defaultdict(list)
for line in (line for path in paths for line in path.open(encoding="utf-8")):
    x=json.loads(line)
    groups[(x["batch_id"],x["group_index"])].append(float(x["reward"]))
nonzero=sum(max(vals)-min(vals)>1e-7 for vals in groups.values())
valid=judged=0
for line in (line for path in paths for line in path.open(encoding="utf-8")):
    row=json.loads(line)
    valid+=int(row.get("valid") is True)
    judged+=int(row.get("judge_reward") is not None)
print(f"Stage2 Pilot: {len(groups)} groups, {nonzero} nonzero-variance, {valid} valid Actions, {judged} semantic Judge scores",flush=True)
if not groups or not nonzero:
    raise SystemExit("No GRPO preference signal; inspect action validity and JSON normalization before full training")
if valid == 0 and judged == 0 and any(
    "valid" in json.loads(line)
    for line in (line for path in paths for line in path.open(encoding="utf-8"))
):
    raise SystemExit("Stage2 Global Judge Pilot has no valid Action; stop before full GRPO")
PY
}
stage2_da_grpo() {
  need_model; need "$DA_DATA/train.parquet"
  if [[ "$SKIP_COMPLETED" == "1" && -f "$DA_GRPO_CKPT/stage2_da_training.json" ]]; then
    say "Reusing completed Stage2 DA GRPO"; return
  fi
  if [[ -d "$DA_GRPO_CKPT" && -n "$(ls -A "$DA_GRPO_CKPT")" && -z "$GRPO_RESUME_FROM" ]]; then
    die "Stage2 DA output exists: $DA_GRPO_CKPT; use a fresh DA_GRPO_CKPT or GRPO_RESUME_FROM"
  fi
  init_stage2_da_args
  local resume=()
  [[ -n "$GRPO_RESUME_FROM" ]] && resume=(--resume_from_checkpoint "$GRPO_RESUME_FROM")
  say "Main Stage2 training: Unsloth + TRL GRPOTrainer, reward=$DA_REWARD_MODE, Risk Head OFF"
  stage2_da_launch "${stage2_da_args[@]}" \
    --output_dir "$DA_GRPO_CKPT" --epochs "$GRPO_EPOCHS" \
    --max_steps "$GRPO_MAX_STEPS" "${resume[@]}"
}

status() {
  say "MODEL=$MODEL | RUN_ROOT=$RUN_ROOT"
  for file in "$BELIEF_DATA/summary.json" "$BELIEF_CKPT/manifest.json" \
              "$DA_DATA/summary.json" "$DA_PILOT_CKPT/stage2_da_training.json" \
              "$DA_GRPO_CKPT/stage2_da_training.json"; do
    [[ -f "$file" ]] && printf 'OK %s\n' "$file" || printf 'MISSING %s\n' "$file"
  done
}
stage2_evidence() {
  need "$BELIEF_CKPT/manifest.json"
  need "$BELIEF_CKPT/adapter/adapter_model.safetensors"
  need "$BELIEF_DATA/splits.json"
  STAGE1_BELIEF_ADAPTER="$BELIEF_CKPT/adapter"
  DA_SPLIT_MAP="$BELIEF_DATA/splits.json"
  DA_DATA="$RUN_ROOT/stage2_evidence"
  DA_GRPO_CKPT="$RUN_ROOT/checkpoints/stage2-evidence-$DA_REWARD_MODE-v2-untrusted-grpo"
  DA_PILOT_CKPT="$RUN_ROOT/checkpoints/stage2-evidence-$DA_REWARD_MODE-v2-untrusted-pilot"
  prepare_grpo; stage2_da_pilot; stage2_da_grpo; status
}
case "${1:-help}" in
  all) belief_export; belief_train; stage2_evidence ;;
  stage2) stage2_evidence ;;
  belief-export|stage1-export) belief_export ;;
  belief-train|stage1-train) belief_train ;;
  prepare-grpo) prepare_grpo ;;
  serve-vllm) stage2_da_serve ;;
  plan-gpus) stage2_da_plan ;;
  stop-vllm) stage2_da_service stop ;;
  preflight) stage2_da_preflight ;;
  pilot) stage2_da_pilot ;;
  grpo) stage2_da_grpo ;;
  judge) stage2_da_judge ;;
  audit-pilot) python -m train_maestro_8b.data.audit_rewards --input "$DA_PILOT_CKPT" ;;
  status) status ;;
  help|-h|--help) usage ;;
  *) usage >&2; die "Unknown pipeline command: $1" ;;
esac
