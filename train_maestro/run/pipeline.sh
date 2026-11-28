#!/usr/bin/env bash
# MAESTRO: Claim evidence learning followed by Global GRPO.
set -Eeuo pipefail

RUN_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$RUN_DIR/../.." && pwd)"
# Exported experiment overrides take precedence over optional local config.env.
if [[ -f "$RUN_DIR/config.env" ]]; then
  declare -A _explicit=()
  while IFS= read -r _key; do
    case "$_key" in
      GRPO_*|DA_*|EVIDENCE_*|MODEL|RUN_ROOT|STAGE1_ADAPTER|STAGE2_TRAINER|SKIP_COMPLETED)
        _explicit["$_key"]="${!_key}" ;;
    esac
  done < <(compgen -e)
  source "$RUN_DIR/config.env"
  for _key in "${!_explicit[@]}"; do
    printf -v "$_key" '%s' "${_explicit[$_key]}"
  done
  unset _explicit _key
fi
cd "$ROOT"

# The stable async profile uses its own native TRL process and outputs.
case "${1:-help}" in
  async-check|async-pilot|async-grpo)
    _async_command="${1#async-}"
    shift
    # Apply the same model/workspace overrides to the async entrypoint.
    export MODEL RUN_ROOT DA_DATA DA_GRPO_CONFIG
    exec python -m train_maestro.run.async_launch "$_async_command" "$@"
    ;;
esac

# Disable optional Unsloth telemetry for both training stages.
export UNSLOTH_DISABLE_STATISTICS="${UNSLOTH_DISABLE_STATISTICS:-1}"

_EXPLICIT_RUN_ROOT="${RUN_ROOT:-}"
RUN_ROOT="${RUN_ROOT:-$ROOT/workspace/maestro}"
[[ "${STAGE2_TRAINER:-da}" == "da" ]] || { echo "Legacy RiskKV route retired" >&2; exit 1; }
STAGE2_TRAINER=da
[[ "${DA_REWARD_MODE:-global}" == "global" ]] || { echo "Legacy reward modes retired; use the global v8 Judge" >&2; exit 1; }
DA_REWARD_MODE=global
DA_GRPO_CONFIG="${DA_GRPO_CONFIG:-$ROOT/train_maestro/policy/grpo_config.yaml}"
DA_UNIFIED_DIR="${DA_UNIFIED_DIR:-$ROOT/environment/data/unified}"
DA_INCLUDE_FALLBACK="${DA_INCLUDE_FALLBACK:-0}"
DA_SPLIT_SEED="${DA_SPLIT_SEED:-17}"
DA_SPLIT_MAP="${DA_SPLIT_MAP:-}"
DA_PILOT_CKPT="${DA_PILOT_CKPT:-$RUN_ROOT/checkpoints/stage2-${DA_REWARD_MODE}-v8-untrusted-pilot}"
DA_PILOT_STEPS="${DA_PILOT_STEPS:-3}"
DA_PILOT_ROWS="${DA_PILOT_ROWS:-16}"
EVIDENCE_DATA="${EVIDENCE_DATA:-$RUN_ROOT/stage1_cer}"
EVIDENCE_CKPT="${EVIDENCE_CKPT:-$RUN_ROOT/checkpoints/stage1-cer}"
EVIDENCE_MAX_LENGTH="${EVIDENCE_MAX_LENGTH:-12288}"
EVIDENCE_ATTN_BACKEND="${EVIDENCE_ATTN_BACKEND:-sdpa}"
EVIDENCE_EPOCHS="${EVIDENCE_EPOCHS:-2}"
EVIDENCE_MAX_STEPS="${EVIDENCE_MAX_STEPS:--1}"
EVIDENCE_SAVE_STEPS="${EVIDENCE_SAVE_STEPS:-100}"
EVIDENCE_SAVE_TOTAL_LIMIT="${EVIDENCE_SAVE_TOTAL_LIMIT:-3}"
EVIDENCE_RESUME_FROM="${EVIDENCE_RESUME_FROM:-}"
EVIDENCE_GRAD_ACCUM="${EVIDENCE_GRAD_ACCUM:-2}"
EVIDENCE_BATCH_SIZE="${EVIDENCE_BATCH_SIZE:-1}"
EVIDENCE_LR="${EVIDENCE_LR:-1e-5}"
EVIDENCE_CF_WEIGHT="${EVIDENCE_CF_WEIGHT:-0.3}"
EVIDENCE_TEMPERATURE="${EVIDENCE_TEMPERATURE:-1.0}"
EVIDENCE_BF16_FULL="${EVIDENCE_BF16_FULL:-1}"
STAGE1_ADAPTER="${STAGE1_ADAPTER:-}"

GRPO_JUDGE_CACHE_JSONL="${GRPO_JUDGE_CACHE_JSONL:-$RUN_ROOT/judge_cache_${STAGE2_TRAINER}_${DA_REWARD_MODE}_v8.jsonl}"
GRPO_VLLM_STARTUP_TIMEOUT="${GRPO_VLLM_STARTUP_TIMEOUT:-600}"
GRPO_AUTO_SERVE="${GRPO_AUTO_SERVE:-1}"
GRPO_VLLM_STATE_DIR="${GRPO_VLLM_STATE_DIR:-$RUN_ROOT/rollout_service}"
SKIP_COMPLETED="${SKIP_COMPLETED:-1}"
GRPO_RESUME_FROM="${GRPO_RESUME_FROM:-}"

resolve_stage2_defaults() {
  local assignments
  assignments="$(python -m train_maestro.policy.config_options \
    --config "$DA_GRPO_CONFIG" --run-root "$_EXPLICIT_RUN_ROOT")" || exit 1
  eval "$assignments"
  DA_PILOT_NEW_TOKENS="${DA_PILOT_NEW_TOKENS:-$GRPO_MAX_NEW_TOKENS}"
}

# Help does not require an installed Python environment.
case "${1:-help}" in
  help|-h|--help) ;;
  *) resolve_stage2_defaults ;;
esac

say() { printf '\n[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }
die() { echo "[ERROR] $*" >&2; exit 1; }
need() { [[ -s "$1" ]] || die "Missing/empty: $1"; }
need_model() { [[ -d "$MODEL" ]] || die "Set MODEL to an existing local base model directory: $MODEL"; }


usage() {
  cat <<'EOF'
Usage: bash train_maestro/run/pipeline.sh COMMAND
  evidence-export  Frozen Unified -> deterministic paired evidence implications
  evidence-train   Evidence Thinking SFT + counterfactual ranking LoRA
  evidence-check   Validate v7 data and native tokenizer without model weights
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
  audit-context  Inspect raw/compact Judge context lengths without starting vLLM
  audit-judge    Summarize measured Judge API token usage
  async-check    Validate isolated stable TRL async profile
  async-pilot    Launch short native AsyncGRPO pilot (pass --help for flags)
  async-grpo     Launch native AsyncGRPO training
  status         Show checkpoints
Stage1: EVIDENCE_DATA, EVIDENCE_CKPT, EVIDENCE_MAX_LENGTH, EVIDENCE_LR,
        EVIDENCE_EPOCHS, EVIDENCE_MAX_STEPS, EVIDENCE_GRAD_ACCUM, EVIDENCE_ATTN_BACKEND,
        EVIDENCE_BATCH_SIZE, EVIDENCE_CF_WEIGHT, EVIDENCE_SAVE_STEPS,
        EVIDENCE_SAVE_TOTAL_LIMIT, EVIDENCE_RESUME_FROM.
Both stages: MODEL, RUN_ROOT, DA_UNIFIED_DIR, DA_SPLIT_MAP, DA_SPLIT_SEED,
             GRPO_LORA_RANK, GRPO_LORA_ALPHA.
EOF
}
evidence_export() {
  local extra=()
  [[ -n "$DA_SPLIT_MAP" ]] && extra+=(--split-map "$DA_SPLIT_MAP")
  # Fresh output keeps old supervision and pilot previews isolated.
  python -m train_maestro.evidence.data \
    --source-dir "$DA_UNIFIED_DIR" --output-dir "$EVIDENCE_DATA" \
    --seed "$DA_SPLIT_SEED" "${extra[@]}"
}

evidence_train() {
  need_model
  need "$EVIDENCE_DATA/train.jsonl"; need "$EVIDENCE_DATA/val.jsonl"
  need "$EVIDENCE_DATA/splits.json"; need "$EVIDENCE_DATA/summary.json"
  local extra=()
  [[ "${1:-}" != "--check" ]] || extra+=(--check_only)
  if [[ -n "$EVIDENCE_RESUME_FROM" && "${1:-}" != "--check" ]]; then
    extra+=(--resume_from_checkpoint "$EVIDENCE_RESUME_FROM")
  fi
  if [[ "$EVIDENCE_BF16_FULL" == "1" ]]; then extra+=(--bf16_full); else extra+=(--load_in_4bit); fi
  python -m train_maestro.evidence.train \
    --config "$DA_GRPO_CONFIG" --model "$MODEL" --train_file "$EVIDENCE_DATA/train.jsonl" \
    --val_file "$EVIDENCE_DATA/val.jsonl" --output_dir "$EVIDENCE_CKPT" \
    --max_length "$EVIDENCE_MAX_LENGTH" --attention_backend "$EVIDENCE_ATTN_BACKEND" \
    --epochs "$EVIDENCE_EPOCHS" --max_steps "$EVIDENCE_MAX_STEPS" \
    --save_steps "$EVIDENCE_SAVE_STEPS" --save_total_limit "$EVIDENCE_SAVE_TOTAL_LIMIT" \
    --batch_size "$EVIDENCE_BATCH_SIZE" --grad_accum "$EVIDENCE_GRAD_ACCUM" \
    --lr "$EVIDENCE_LR" \
    --lora_rank "$GRPO_LORA_RANK" --lora_alpha "$GRPO_LORA_ALPHA" \
    --cf_weight "$EVIDENCE_CF_WEIGHT" --temperature "$EVIDENCE_TEMPERATURE" "${extra[@]}"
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
    python -m train_maestro.data.prepare_grpo \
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
    --epochs "$GRPO_EPOCHS" --max_steps "$GRPO_MAX_STEPS"
    --kl_coef "$GRPO_KL_COEF" --clip_epsilon "$GRPO_CLIP_EPSILON"
    --warmup_ratio "$GRPO_WARMUP_RATIO" --seed "$GRPO_SEED"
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
    --micro_batch_size "$DA_MICRO_BATCH"
    --gradient_accumulation_steps "$DA_GRAD_ACCUM"
  )
  # Optional CLI overrides must never make this initializer fail under
  # `set -e` when the final value is empty.
  if [[ -n "$STAGE1_ADAPTER" ]]; then
    stage2_da_args+=(--stage1_adapter "$STAGE1_ADAPTER")
  fi
  return 0
}
stage2_da_launch() {
  init_stage2_plan_args
  stage2_da_check "$@"
  stage2_da_ensure
  python -m train_maestro.run.launch_grpo --role train \
    --config "$DA_GRPO_CONFIG" --model "$MODEL" "${stage2_plan_args[@]}" -- "$@"
}
stage2_plan_args=()
init_stage2_plan_args() {
  stage2_plan_args=(--gpu-memory-utilization "$GRPO_VLLM_MEMORY_UTILIZATION"
    --num-generations "$GRPO_GENERATIONS" --micro-batch-size "$DA_MICRO_BATCH"
    --gradient-accumulation-steps "$DA_GRAD_ACCUM")
}
stage2_da_serve() {
  init_stage2_plan_args
  need_model
  python -m train_maestro.run.launch_grpo --role serve \
    --config "$DA_GRPO_CONFIG" --model "$MODEL" \
    "${stage2_plan_args[@]}"
}
stage2_da_service() {
  init_stage2_plan_args
  python -m train_maestro.run.launch_grpo --role "$1" \
    --config "$DA_GRPO_CONFIG" --model "$MODEL" \
    --state-dir "$GRPO_VLLM_STATE_DIR" --startup-timeout "$GRPO_VLLM_STARTUP_TIMEOUT" \
    "${stage2_plan_args[@]}"
}
stage2_da_ensure() {
  case "$GRPO_AUTO_SERVE" in
    1) stage2_da_service ensure ;;
    0) stage2_da_service health ;;
    *) die "GRPO_AUTO_SERVE must be 0 or 1" ;;
  esac
}
stage2_da_preflight() {
  init_stage2_da_args
  stage2_da_check "${stage2_da_args[@]}" --output_dir "$DA_GRPO_CKPT"
  stage2_da_ensure
}
stage2_da_plan() {
  init_stage2_plan_args
  python -m train_maestro.run.launch_grpo --role serve \
    --config "$DA_GRPO_CONFIG" --model "$MODEL" --dry-run \
    "${stage2_plan_args[@]}"
  init_stage2_da_args
  python -m train_maestro.run.launch_grpo --role train \
    --config "$DA_GRPO_CONFIG" --model "$MODEL" --dry-run "${stage2_plan_args[@]}" -- "${stage2_da_args[@]}" \
    --output_dir "$DA_GRPO_CKPT"
}
stage2_da_check() {
  need_model; need "$DA_DATA/train.parquet"
  python -m train_maestro.policy.train da "$@" --check
}
stage2_da_judge() {
  need "$DA_DATA/train.parquet"
  init_stage2_da_args
  python -m train_maestro.policy.train da "${stage2_da_args[@]}" \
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
    --output_dir "$DA_GRPO_CKPT" "${resume[@]}"
}

status() {
  say "MODEL=$MODEL | RUN_ROOT=$RUN_ROOT"
  for file in "$EVIDENCE_DATA/summary.json" "$EVIDENCE_CKPT/manifest.json" \
              "$DA_DATA/summary.json" "$DA_PILOT_CKPT/stage2_da_training.json" \
              "$DA_GRPO_CKPT/stage2_da_training.json"; do
    [[ -f "$file" ]] && printf 'OK %s\n' "$file" || printf 'MISSING %s\n' "$file"
  done
}
stage2_evidence() {
  need "$EVIDENCE_CKPT/manifest.json"
  need "$EVIDENCE_CKPT/adapter/adapter_model.safetensors"
  need "$EVIDENCE_DATA/splits.json"
  STAGE1_ADAPTER="$EVIDENCE_CKPT/adapter"
  DA_SPLIT_MAP="$EVIDENCE_DATA/splits.json"
  DA_DATA="$RUN_ROOT/stage2_evidence"
  DA_GRPO_CKPT="$RUN_ROOT/checkpoints/stage2-cer-$DA_REWARD_MODE-v8-untrusted-grpo"
  DA_PILOT_CKPT="$RUN_ROOT/checkpoints/stage2-evidence-$DA_REWARD_MODE-v8-untrusted-pilot"
  prepare_grpo; stage2_da_pilot; stage2_da_grpo; status
}
case "${1:-help}" in
  all) evidence_export; evidence_train; stage2_evidence ;;
  stage2) stage2_evidence ;;
  evidence-export) evidence_export ;;
  evidence-train) evidence_train ;;
  evidence-check) evidence_train --check ;;
  prepare-grpo) prepare_grpo ;;
  serve-vllm) stage2_da_serve ;;
  plan-gpus) stage2_da_plan ;;
  stop-vllm) stage2_da_service stop ;;
  preflight) stage2_da_preflight ;;
  pilot) stage2_da_pilot ;;
  grpo) stage2_da_grpo ;;
  judge) stage2_da_judge ;;
  audit-pilot) python -m train_maestro.data.audit_rewards --input "$DA_PILOT_CKPT" ;;
  audit-context) init_stage2_da_args; stage2_da_check "${stage2_da_args[@]}" --output_dir "$DA_GRPO_CKPT" ;;
  audit-judge) python -m train_maestro.data.audit_judge_usage --cache "$GRPO_JUDGE_CACHE_JSONL" ;;
  status) status ;;
  help|-h|--help) usage ;;
  *) usage >&2; die "Unknown pipeline command: $1" ;;
esac
