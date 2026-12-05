#!/usr/bin/env bash
# Run a fresh real-model batch, or stop after both pre-review capacity screens.
set -Eeuo pipefail
if [[ $# -lt 4 ]]; then
  echo "Usage: bash environment/run_batch.sh BATCH_ROOT TASK_CANDIDATES PRESERVING_TARGET DISRUPTING_TARGET [--capacity-only | --parallel-interventions]" >&2
  exit 2
fi
BATCH="$1"
TASK_CANDIDATES="$2"
PRESERVING_TARGET="$3"
DISRUPTING_TARGET="$4"
shift 4
CAPACITY_ONLY=0
PARALLEL_INTERVENTIONS=0
while (( $# )); do
  case "$1" in
    --capacity-only) CAPACITY_ONLY=1 ;;
    --parallel-interventions) PARALLEL_INTERVENTIONS=1 ;;
    *) echo "Unknown batch option: $1" >&2; exit 2 ;;
  esac
  shift
done
if (( CAPACITY_ONLY && PARALLEL_INTERVENTIONS )); then
  echo "Capacity-only and parallel-interventions are mutually exclusive." >&2
  exit 2
fi
if [[ -z "$BATCH" || ! "$TASK_CANDIDATES" =~ ^[1-9][0-9]*$ || ! "$PRESERVING_TARGET" =~ ^[1-9][0-9]*$ || ! "$DISRUPTING_TARGET" =~ ^[1-9][0-9]*$ ]]; then
  echo "A nonempty batch path and positive integer budgets are required." >&2
  exit 2
fi
# Resolve relative paths from the repository root, like the canonical YAMLs.
cd "$(dirname "$0")/.."
if [[ -e "$BATCH" || -L "$BATCH" ]]; then
  echo "Batch root already exists: $BATCH. Use a fresh root, or resume the original stage manually." >&2
  exit 2
fi
preflight_args=(--questions "$TASK_CANDIDATES")
if (( CAPACITY_ONLY )); then
  preflight_args+=(--capacity-only)
fi
# Validate all applicable services before creating a production directory.
python -m environment.maintenance.preflight "${preflight_args[@]}"
mkdir -p "$(dirname "$BATCH")"
mkdir "$BATCH"
# Keep redirected production logs readable. Modern tqdm honors this default;
# an explicitly supplied environment setting still takes precedence.
if [[ ! -t 2 ]]; then
  export TQDM_MININTERVAL="${TQDM_MININTERVAL:-5}"
fi
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
printf '%s\n' '============================================================' \
  '  MAESTRO | Environment' \
  '  Executable Tasks / Canonical Trajectories / Evidence Interventions' \
  '============================================================'
printf '  Batch        %s\n  Candidates   %s | Preserving=%s | Disrupting=%s\n' \
  "$BATCH" "$TASK_CANDIDATES" "$PRESERVING_TARGET" "$DISRUPTING_TARGET"
if (( CAPACITY_ONLY )); then
  printf '  Mode         capacity-only (no publication)\n'
elif (( PARALLEL_INTERVENTIONS )); then
  printf '  Mode         production | parallel interventions\n'
else
  printf '  Mode         production | sequential interventions\n'
fi
python -m environment construct-tasks \
  --target "$TASK_CANDIDATES" --output-dir "$BATCH/tasks"
python -m environment synthesize-trajectories \
  --scenes "$BATCH/tasks/questions/scenes.jsonl" \
  --max-scenes "$TASK_CANDIDATES" --output-dir "$BATCH/canonical"
if (( CAPACITY_ONLY )); then
  # Canonical generation still uses the real review models. From here on
  # the audit and two capacity screens do not initialize review clients.
  python -m environment audit-evidence-opportunities \
    --scenes "$BATCH/canonical/main/accepted_scenes.jsonl" \
    --reports "$BATCH/canonical/subagent/subtasks.jsonl" \
    --episodes "$BATCH/canonical/main/episodes.jsonl" \
    --output "$BATCH/evidence_opportunities.json" --summary
  python -m environment intervene-preserving \
    --canonical-dir "$BATCH/canonical" --target "$PRESERVING_TARGET" \
    --output-dir "$BATCH/capacity_preserving" --capacity-only
  python -m environment intervene-disrupting \
    --canonical-dir "$BATCH/canonical" --target "$DISRUPTING_TARGET" \
    --output-dir "$BATCH/capacity_disrupting" --capacity-only
  printf '[Environment] Capacity diagnostics only; no intervention publication, Unified export, or training. Inspect both capacity.json and summary.json files.\n'
  exit 0
fi
preserving_args=(--canonical-dir "$BATCH/canonical" --target "$PRESERVING_TARGET")
disrupting_args=(--canonical-dir "$BATCH/canonical" --target "$DISRUPTING_TARGET")
if (( PARALLEL_INTERVENTIONS )); then
  # Both banks read only the immutable Canonical inputs.
  mkdir -p "$BATCH/logs"
  preserving_pid=""
  disrupting_pid=""
  stop_workers() {
    for pid in "$preserving_pid" "$disrupting_pid"; do
      if [[ -n "$pid" ]]; then
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
      fi
    done
  }
  trap stop_workers EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  printf '[Environment] Parallel intervention review; logs: %s/logs/{goal_preserving,goal_disrupting}.log\n' "$BATCH"
  python -m environment intervene-preserving "${preserving_args[@]}" \
    --output-dir "$BATCH/goal_preserving" >"$BATCH/logs/goal_preserving.log" 2>&1 &
  preserving_pid=$!
  python -m environment intervene-disrupting "${disrupting_args[@]}" \
    --output-dir "$BATCH/goal_disrupting" \
    >"$BATCH/logs/goal_disrupting.log" 2>&1 &
  disrupting_pid=$!
  # Wait for both independent banks; preserve successful work even if the
  # other fails. Never export while either generation process is unfinished.
  preserving_status=0
  disrupting_status=0
  wait "$preserving_pid" || preserving_status=$?
  preserving_pid=""
  wait "$disrupting_pid" || disrupting_status=$?
  disrupting_pid=""
  trap - EXIT INT TERM
  if (( preserving_status || disrupting_status )); then
    printf '[Environment] Intervention failure: preserving=%s disrupting=%s; inspect logs.\n' \
      "$preserving_status" "$disrupting_status" >&2
    exit 1
  fi
else
  python -m environment intervene-preserving "${preserving_args[@]}" \
    --output-dir "$BATCH/goal_preserving"
  python -m environment intervene-disrupting "${disrupting_args[@]}" \
    --output-dir "$BATCH/goal_disrupting"
fi
python -m environment.data_export --batch-dir "$BATCH" --summary
# The generation commands can finish with partial yield. Do not treat that
# as success: the gate checks the exact target, coverage and frozen integrity.
python -m environment.maintenance.validate_batch \
  --batch-dir "$BATCH" --questions "$TASK_CANDIDATES" --disrupting-target "$DISRUPTING_TARGET" --preserving-target "$PRESERVING_TARGET" \
  --output "$BATCH/acceptance.json"
