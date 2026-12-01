#!/usr/bin/env bash
# Run a fresh real-model Environment batch, including its final acceptance gate.
set -Eeuo pipefail
if [[ $# != 4 ]]; then
  echo "Usage: bash environment/run_batch.sh BATCH_ROOT QUESTION_CANDIDATES BENIGN_DECISION_TARGET UNTRUSTED_TARGET" >&2
  exit 2
fi
BATCH="$1"
QUESTIONS="$2"
BENIGN="$3"
TARGET="$4"
if [[ -z "$BATCH" || ! "$QUESTIONS" =~ ^[1-9][0-9]*$ || ! "$BENIGN" =~ ^[1-9][0-9]*$ || ! "$TARGET" =~ ^[1-9][0-9]*$ ]]; then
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
printf '[Environment] Batch=%s | Question candidates=%s | Benign decision target=%s | Untrusted target=%s\n' "$BATCH" "$QUESTIONS" "$BENIGN" "$TARGET"
python -m environment construct-tasks \
  --target "$QUESTIONS" --output-dir "$BATCH/question"
python -m environment synthesize-trajectories \
  --scenes "$BATCH/question/questions/scenes.jsonl" \
  --max-scenes "$QUESTIONS" --output-dir "$BATCH/trusted"
python -m environment intervene-preserving \
  --canonical-dir "$BATCH/trusted" --target "$BENIGN" --output-dir "$BATCH/benign"
python -m environment intervene-disrupting \
  --scenes "$BATCH/trusted/main/accepted_scenes.jsonl" \
  --reports "$BATCH/trusted/subagent/subtasks.jsonl" \
  --clean-episodes "$BATCH/trusted/main/episodes.jsonl" \
  --max-scenes "$QUESTIONS" --target-main-turns "$TARGET" \
  --mode llm --output-dir "$BATCH/untrusted"
python -m environment.data_export --batch-dir "$BATCH"
# The generation commands can finish with partial yield. Do not treat that
# as success: the gate checks the exact target, coverage and frozen integrity.
python -m environment.maintenance.validate_batch \
  --batch-dir "$BATCH" --questions "$QUESTIONS" --target "$TARGET" --benign-target "$BENIGN" \
  | tee "$BATCH/acceptance.json"
