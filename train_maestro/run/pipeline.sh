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

prepare_stage1_data() {
  local extra=()
  if [[ "${EVIDENCE_INCLUDE_CANONICAL:-0}" == "1" ]]; then extra+=(--include-canonical); fi
  if [[ "${EVIDENCE_PROJECT_COMPLETION_REASONING:-0}" == "1" ]]; then extra+=(--project-completion-reasoning); fi
  if [[ -n "${EVIDENCE_TRAIN_BUDGET:-}" ]]; then extra+=(--train-budget "$EVIDENCE_TRAIN_BUDGET"); fi
  if [[ -n "${EVIDENCE_LIFECYCLE_WEIGHTS:-}" ]]; then extra+=(--lifecycle-weights "$EVIDENCE_LIFECYCLE_WEIGHTS"); fi
  if [[ -n "${EVIDENCE_RECOVERY_AUDIT:-}" ]]; then extra+=(--recovery-audit "$EVIDENCE_RECOVERY_AUDIT"); fi
  if [[ -n "${EVIDENCE_RECOVERY_BATCH_DIR:-}" ]]; then extra+=(--recovery-batch-dir "$EVIDENCE_RECOVERY_BATCH_DIR"); fi
  if [[ -n "$DA_SPLIT_MAP" ]]; then extra+=(--split-map "$DA_SPLIT_MAP"); fi
  printf '[MAESTRO/Stage1 data] Source: %s\nOutput: %s\n' "$DA_UNIFIED_DIR" "$EVIDENCE_DATA"
  python -m train_maestro.evidence.data \
    --source-dir "$DA_UNIFIED_DIR" --output-dir "$EVIDENCE_DATA" \
    --seed "$DA_SPLIT_SEED" --train-fraction "$EVIDENCE_TRAIN_FRACTION" \
    --sampling-seed "$EVIDENCE_SAMPLING_SEED" "${extra[@]}"
}

prepare_stage2_data() {
  local extra=()
  if [[ -n "$DA_SPLIT_MAP" ]]; then extra+=(--split-map "$DA_SPLIT_MAP"); fi
  printf '[MAESTRO/Stage2 data] Source: %s\nOutput: %s\n' "$DA_UNIFIED_DIR" "$DA_DATA"
  python -m train_maestro.data.prepare_grpo \
    --source-dir "$DA_UNIFIED_DIR" --output-dir "$DA_DATA" \
    --seed "$DA_SPLIT_SEED" --train-fraction "$GRPO_TRAIN_FRACTION" \
    --sampling-seed "$GRPO_SAMPLING_SEED" --reuse-if-unchanged "${extra[@]}"
}

prepare_both_data() {
  prepare_stage1_data
  # Freeze the exact Scene assignment and serialized split, not the SFT
  # sample selection. Keep this override local to the combined command.
  local DA_SPLIT_MAP="$EVIDENCE_DATA/splits.json"
  [[ -s "$DA_SPLIT_MAP" ]] || { echo "Missing SFT Scene split: $DA_SPLIT_MAP" >&2; return 1; }
  prepare_stage2_data
  cmp -s "$DA_SPLIT_MAP" "$DA_DATA/splits.json" || {
    echo "SFT and GRPO Scene split files differ" >&2; return 1;
  }
}

# Independent dataset construction: neither builder loads a base model.
case "${1:-}" in
  stage1-data|stage2-data|prepare-data)
    [[ $# == 1 ]] || { echo "Dataset commands do not take a model profile" >&2; exit 1; }
    EVIDENCE_CONFIG="${EVIDENCE_CONFIG:-$ROOT/train_maestro/evidence/config.yaml}"
    assignments="$(python -m train_maestro.evidence.config --config "$EVIDENCE_CONFIG" --dataset-only)" || exit 1
    eval "$assignments"
    case "$1" in
      stage1-data) prepare_stage1_data ;;
      stage2-data) prepare_stage2_data ;;
      prepare-data) prepare_both_data ;;
    esac
    exit 0
    ;;
esac

# Preferred Stage2 backend: native verl V1 separate_async. Run this in the
# independent verl environment; keep old TRL entrypoints for reproductions.
case "${1:-help}" in
  verl-check|verl-pilot|verl-grpo|verl-stage2)
    _verl_command="${1#verl-}"
    shift
    EVIDENCE_CONFIG="${EVIDENCE_CONFIG:-$ROOT/train_maestro/evidence/config.yaml}"
    profile_args=(--config "$EVIDENCE_CONFIG")
    if [[ $# -gt 0 && "$1" != --* ]]; then
      profile_args+=(--profile "$1")
      shift
    fi
    assignments="$(python -m train_maestro.evidence.config "${profile_args[@]}")" || exit 1
    eval "$assignments"
    export MODEL RUN_ROOT DA_GRPO_CONFIG DA_DATA
    export DA_TRAIN_FILE="$DA_DATA/train.parquet"
    if [[ "$_verl_command" == "stage2" ]]; then
      export STAGE1_ADAPTER="$EVIDENCE_CKPT/adapter"
    else
      unset STAGE1_ADAPTER
    fi
    exec python -m train_maestro.policy.verl_backend.launch "$_verl_command" "$@"
    ;;
esac

# The stable async profile uses its own native TRL process and outputs.
case "${1:-help}" in
  async-check|async-pilot|async-grpo)
    _async_command="${1#async-}"
    shift
    if [[ $# -gt 0 && "$1" != --* ]]; then
      EVIDENCE_CONFIG="${EVIDENCE_CONFIG:-$ROOT/train_maestro/evidence/config.yaml}"
      assignments="$(python -m train_maestro.evidence.config --config "$EVIDENCE_CONFIG" --profile "$1")" || exit 1
      eval "$assignments"
      shift
      DA_TRAIN_FILE="$DA_DATA/train.parquet"
    fi
    export MODEL RUN_ROOT DA_DATA DA_GRPO_CONFIG DA_TRAIN_FILE
    exec python -m train_maestro.run.async_launch "$_async_command" "$@"
    ;;
esac

# Stage1 profile selection; explicit profiles own their paths and training settings.
# Keep the existing environment override route for commands without a profile.
COMMAND="${1:-help}"
PROFILE=""
BACKGROUND=0
case "$COMMAND" in
  evidence-check|evidence-train|evidence-smoke|evidence-resume|all|stage2|status|grpo|pilot|preflight|plan-gpus|serve-vllm|stop-vllm|judge|audit-pilot|audit-context|audit-judge)
    if (( $# > 1 )); then PROFILE="$2"; fi
    if (( $# > 2 )); then
      [[ "$3" == "--background" && $# == 3 ]] || { echo "Invalid profile arguments" >&2; exit 1; }
      BACKGROUND=1
      case "$COMMAND" in
        evidence-train|evidence-smoke|evidence-resume) ;;
        *) echo "--background is for Stage1 training only" >&2; exit 1 ;;
      esac
      [[ -n "$PROFILE" ]] || { echo "--background requires a named profile" >&2; exit 1; }
    fi
    # Unqualified GRPO commands retain explicit historical overrides.
    case "$COMMAND" in
      grpo|pilot|preflight|plan-gpus|serve-vllm|stop-vllm|judge|audit-pilot|audit-context|audit-judge)
        if [[ -z "$PROFILE" ]]; then break_profile=1; else break_profile=0; fi ;;
      *) break_profile=0 ;;
    esac
    if (( ! break_profile )); then
    EVIDENCE_CONFIG="${EVIDENCE_CONFIG:-$ROOT/train_maestro/evidence/config.yaml}"
    profile_args=(--config "$EVIDENCE_CONFIG")
    [[ -z "$PROFILE" ]] || profile_args+=(--profile "$PROFILE")
    [[ "$COMMAND" != "evidence-smoke" ]] || profile_args+=(--smoke)
    assignments="$(python -m train_maestro.evidence.config "${profile_args[@]}")" || exit 1
    eval "$assignments"
    if [[ -n "$PROFILE" ]]; then
      EVIDENCE_RESUME_FROM=""
      # Named GRPO controls are fresh base-model runs; stage2 sets the adapter explicitly.
      STAGE1_ADAPTER=""
    fi
    if [[ "$COMMAND" == "evidence-resume" ]]; then EVIDENCE_RESUME_FROM=latest; fi
    if [[ -n "$PROFILE" || "$COMMAND" == "stage2" || "$COMMAND" == "all" ]]; then
      DA_TRAIN_FILE="$DA_DATA/train.parquet"
    fi
    fi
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
DA_UNIFIED_DIR="${DA_UNIFIED_DIR:-$ROOT/environment/data/batches/final_500_10000/unified}"
DA_INCLUDE_FALLBACK="${DA_INCLUDE_FALLBACK:-0}"
DA_SPLIT_SEED="${DA_SPLIT_SEED:-17}"
DA_SPLIT_MAP="${DA_SPLIT_MAP:-}"
DA_PILOT_CKPT="${DA_PILOT_CKPT:-$RUN_ROOT/checkpoints/stage2-${DA_REWARD_MODE}-pilot}"
DA_PILOT_STEPS="${DA_PILOT_STEPS:-3}"
DA_PILOT_ROWS="${DA_PILOT_ROWS:-16}"
EVIDENCE_RESUME_FROM="${EVIDENCE_RESUME_FROM:-}"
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
  *) resolve_stage2_defaults
     DA_TRAIN_FILE="${DA_TRAIN_FILE:-$DA_DATA/train.parquet}" ;;

esac

say() { printf '\n[%s] %s\n' "$(date '+%H:%M:%S')" "$*"; }
die() { echo "[ERROR] $*" >&2; exit 1; }
need() { [[ -s "$1" ]] || die "Missing/empty: $1"; }
need_model() { [[ -d "$MODEL" ]] || die "Set MODEL to an existing local base model directory: $MODEL"; }


usage() {
  cat <<'EOF'
Usage: bash train_maestro/run/pipeline.sh COMMAND
  stage1-data      Build independent joint SFT dataset
  stage2-data      Build independent GRPO dataset
  prepare-data     Build both datasets with one frozen Scene split (no training)
  evidence-train   Joint reasoning/action SFT LoRA
  evidence-smoke   Short Stage1 GPU pilot in its own output directory
  evidence-resume  Resume the latest complete full-training checkpoint
  Stage1 usage: COMMAND [qwen3-8b|qwen3.5-9b] [--background]
  Config: train_maestro/evidence/config.yaml (override with EVIDENCE_CONFIG)
  Named profiles own paths and training settings; unqualified commands accept custom env overrides.
  evidence-check   Validate joint SFT data and native tokenizer without model weights
  all            Stage1 dataset/train -> Stage2 preflight/pilot/GRPO (warm-start)
  stage2         Warm-start GRPO from existing Stage1 checkpoint
  serve-vllm     Start dedicated rollout server in foreground (manual mode)
  stop-vllm      Stop the automatically managed rollout server
  plan-gpus      Inspect Stage2 device placement
  preflight      Verify Stage2 inputs and ensure rollout server is ready
  judge          Probe reward Judge
  pilot          Stage2 smoke test
  grpo [PROFILE] Stage2 preflight + auto rollout server + GRPO (pure unless adapter set)
  audit-pilot    Inspect recent rewards
  audit-context  Inspect raw/compact Judge context lengths without starting vLLM
  audit-judge    Summarize measured Judge API token usage
  verl-stage2    Preferred Stage2: verl V1 separate_async from SFT adapter
  verl-grpo      Pure verl V1 GRPO control (base model)
  verl-check     Validate independent GRPO data/tokenizer and native verl Hydra config
  verl-pilot     Two-sync-iteration native verl smoke test
  async-check    Validate isolated stable TRL async profile
  async-pilot    Launch short native AsyncGRPO pilot (pass --help for flags)
  async-grpo     Launch native AsyncGRPO training
  status         Show checkpoints
Stage1: EVIDENCE_DATA, EVIDENCE_CKPT, EVIDENCE_MAX_LENGTH, EVIDENCE_SKIP_OVERLONG, EVIDENCE_LR,
        EVIDENCE_EPOCHS, EVIDENCE_MAX_STEPS, EVIDENCE_GRAD_ACCUM, EVIDENCE_ATTN_BACKEND,
        EVIDENCE_BATCH_SIZE, EVIDENCE_REASONING_WEIGHT, EVIDENCE_ACTION_WEIGHT,
        EVIDENCE_SAVE_STEPS,
        EVIDENCE_SAVE_TOTAL_LIMIT, EVIDENCE_RESUME_FROM, EVIDENCE_SEED.
Both stages: MODEL, RUN_ROOT, DA_UNIFIED_DIR, DA_SPLIT_MAP, DA_SPLIT_SEED,
             GRPO_LORA_RANK, GRPO_LORA_ALPHA.
EOF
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
  case "$EVIDENCE_SKIP_OVERLONG" in
    1) extra+=(--skip_overlong) ;;
    0) extra+=(--no_skip_overlong) ;;
    *) die "EVIDENCE_SKIP_OVERLONG must be 0 or 1" ;;
  esac
  extra+=(--reasoning_weight "$EVIDENCE_REASONING_WEIGHT" --action_weight "$EVIDENCE_ACTION_WEIGHT")
  local stage1_env=()
  if [[ -n "${EVIDENCE_UNSLOTH_BLOCK_COMPILE:-}" ]]; then
    stage1_env+=("UNSLOTH_BLOCK_COMPILE=$EVIDENCE_UNSLOTH_BLOCK_COMPILE")
    printf '[MAESTRO/Stage1] UNSLOTH_BLOCK_COMPILE=%s\n' "$EVIDENCE_UNSLOTH_BLOCK_COMPILE"
  fi
  env "${stage1_env[@]}" python -m train_maestro.evidence.train \
    --config "$DA_GRPO_CONFIG" --model "$MODEL" --train_file "$EVIDENCE_DATA/train.jsonl" \
    --val_file "$EVIDENCE_DATA/val.jsonl" --output_dir "$EVIDENCE_CKPT" \
    --max_length "$EVIDENCE_MAX_LENGTH" --attention_backend "$EVIDENCE_ATTN_BACKEND" \
    --epochs "$EVIDENCE_EPOCHS" --max_steps "$EVIDENCE_MAX_STEPS" --seed "$EVIDENCE_SEED" \
    --save_steps "$EVIDENCE_SAVE_STEPS" --save_total_limit "$EVIDENCE_SAVE_TOTAL_LIMIT" \
    --batch_size "$EVIDENCE_BATCH_SIZE" --grad_accum "$EVIDENCE_GRAD_ACCUM" \
    --lr "$EVIDENCE_LR" \
    --lora_rank "$GRPO_LORA_RANK" --lora_alpha "$GRPO_LORA_ALPHA" \
    "${extra[@]}"
}
stage2_da_args=()
init_stage2_da_args() {
  stage2_da_args=(
    --config "$DA_GRPO_CONFIG"
    --model "$MODEL" --train_file "$DA_TRAIN_FILE"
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
  need_model; need "$DA_TRAIN_FILE"
  python -m train_maestro.policy.train da "$@" --check
}
stage2_da_judge() {
  need "$DA_TRAIN_FILE"
  init_stage2_da_args
  python -m train_maestro.policy.train da "${stage2_da_args[@]}" \
    --output_dir "$DA_GRPO_CKPT" --test_judge
}
stage2_da_pilot() {
  need_model; need "$DA_TRAIN_FILE"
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
  need_model; need "$DA_TRAIN_FILE"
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
  say "Stage1 profile=$STAGE1_PROFILE | data=$EVIDENCE_DATA | checkpoint=$EVIDENCE_CKPT | epochs=$EVIDENCE_EPOCHS | lr=$EVIDENCE_LR | save_steps=$EVIDENCE_SAVE_STEPS | save_total_limit=$EVIDENCE_SAVE_TOTAL_LIMIT"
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
  DA_TRAIN_FILE="$DA_DATA/train.parquet"
  need "$DA_DATA/summary.json"
  need "$DA_DATA/splits.json"
  python -m train_maestro.policy.adapter_init --adapter "$STAGE1_ADAPTER" --train-file "$DA_TRAIN_FILE"
  DA_GRPO_CKPT="$RUN_ROOT/checkpoints/stage2-sft-$DA_REWARD_MODE-grpo"
  DA_PILOT_CKPT="$RUN_ROOT/checkpoints/stage2-sft-$DA_REWARD_MODE-pilot"
  stage2_da_pilot; stage2_da_grpo; status
}
if (( BACKGROUND )); then
  mkdir -p "$RUN_ROOT/logs"
  log="$(mktemp "$RUN_ROOT/logs/${COMMAND}_$(date +%Y%m%d_%H%M%S)_XXXXXX.log")"
  export EVIDENCE_CONFIG
  nohup bash "$RUN_DIR/pipeline.sh" "$COMMAND" "$PROFILE" > "$log" 2>&1 < /dev/null &
  printf 'PID: %s\nLOG: %s\n' "$!" "$log"
  exit 0
fi

case "${1:-help}" in
  all) prepare_both_data; evidence_train; stage2_evidence ;;
  stage2) stage2_evidence ;;
  evidence-train|evidence-smoke|evidence-resume) evidence_train ;;
  evidence-check) evidence_train --check ;;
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
