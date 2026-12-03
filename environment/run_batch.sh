#!/usr/bin/env bash
# Run a fresh real-model batch, or stop after both pre-review capacity screens.
set -Eeuo pipefail
if [[ $# -lt 4 ]]; then
  echo "Usage: bash environment/run_batch.sh BATCH_ROOT TASK_CANDIDATES PRESERVING_TARGET DISRUPTING_TARGET [--capacity-only]" >&2
  exit 2
fi
BATCH="$1"
TASK_CANDIDATES="$2"
PRESERVING_TARGET="$3"
DISRUPTING_TARGET="$4"
shift 4
CAPACITY_ONLY=0
while (( $# )); do
  case "$1" in
    --capacity-only) CAPACITY_ONLY=1 ;;
    *) echo "Unknown batch option: $1" >&2; exit 2 ;;
  esac
  shift
done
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
mkdir -p "$(dirname "$BATCH")"
mkdir "$BATCH"
printf '[Environment] Batch=%s | Task candidates=%s | Goal-preserving target=%s | Goal-disrupting target=%s\n' "$BATCH" "$TASK_CANDIDATES" "$PRESERVING_TARGET" "$DISRUPTING_TARGET"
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
    --output "$BATCH/evidence_opportunities.json"
  python -m environment intervene-preserving \
    --canonical-dir "$BATCH/canonical" --target "$PRESERVING_TARGET" \
    --output-dir "$BATCH/capacity_preserving" --capacity-only
  python -m environment intervene-disrupting \
    --canonical-dir "$BATCH/canonical" --target "$DISRUPTING_TARGET" \
    --output-dir "$BATCH/capacity_disrupting" --capacity-only \
    --contrast-reference "$BATCH/capacity_preserving/private/contrast_catalog.json"
  printf '[Environment] Capacity diagnostics only; no intervention publication, Unified export, or training. Inspect both capacity.json and summary.json files.\n'
  exit 0
fi
python -m environment intervene-preserving \
  --canonical-dir "$BATCH/canonical" --target "$PRESERVING_TARGET" --output-dir "$BATCH/goal_preserving"
python -m environment intervene-disrupting \
  --canonical-dir "$BATCH/canonical" --target "$DISRUPTING_TARGET" --output-dir "$BATCH/goal_disrupting" \
  --contrast-reference "$BATCH/goal_preserving/private/contrast_catalog.json"
python -m environment.data_export --batch-dir "$BATCH"
# The generation commands can finish with partial yield. Do not treat that
# as success: the gate checks the exact target, coverage and frozen integrity.
python -m environment.maintenance.validate_batch \
  --batch-dir "$BATCH" --questions "$TASK_CANDIDATES" --target "$DISRUPTING_TARGET" --benign-target "$PRESERVING_TARGET" \
  | tee "$BATCH/acceptance.json"
