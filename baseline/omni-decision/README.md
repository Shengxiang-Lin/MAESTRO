# Omni-Decision (training-free, O1-adapted)

Paper: [Omni-Decision: Evidence-Ledger Planning for Omni-Modal Agents](https://arxiv.org/abs/2607.11433).
Independent inference-only adaptation, not the full State-SFT / Decision-RL model.

The task-local ledger maintains needs, facts, evidence and conflicts (U/F/E/C).
The same metered Main LLM initializes the needs and reviews only newly delivered
Sub-Agent reports. Deterministic deltas retain evidence provenance and prerequisite
values. Report agreement is not proof of truth. Main receives the ledger and latest
reports instead of the full history. A closure check and Answer Critic guard complete;
a blocked completion replans once in the same round. A best-effort final-round
answer is explicitly marked forced if closure fails. All critics reuse O1's JSON parser, validate the schema against a staged ledger,
and retry malformed outputs at most twice (three generations total). Failed
outputs and stage names are logged. Exhausted format retries fail the task;
semantic verdicts are not retried and there is no silent O1 fallback.

Reuses O1 delegate/complete tools, parallel execution, action schema, model registry,
runner, evaluation, task budget and cost logging. No oracle inputs or training.

## Run from repository root

    python baseline/omni-decision/bench_omni_decision_omnigaia.py \
      --config baseline/omni-decision/config/omnigaia/final/omni_decision_omnigaia_qwen3_8b_qwen37_flash.yaml

Add `--max-tasks 3 --max-concurrency 1` for a smoke test.
Use `--tasks`, `--task_ids_file`, or `--skip_completed` as in O1.
MM-BrowseComp uses the same entrypoint and its own final YAML.

Final configs mirror O1 model/tool settings and frozen task IDs, with separate
log paths. Local model paths are inherited and must match the running machine.
Critic and Planner share the configured Main model and cost monitor.

Trajectories include `decision_record` with ledger snapshots, new report IDs,
gate outcome and forced-answer flag. Compare accuracy, calls, tokens, latency,
cost and forced answers. This is not a claim of official reproduction.

## Tests

    python -m unittest discover -s baseline/omni-decision -p 'test_*.py'

Reducer tests need no API or model weights.
