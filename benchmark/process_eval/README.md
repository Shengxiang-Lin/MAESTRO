# Offline trajectory process evaluation

Run from the repository root. The evaluator does not rerun agents or tools and
does not modify input trajectories. It reuses config/model_config.yaml and the
registered local-qwen3.5-9b vLLM service (default port 8807, GPU 2).
Set QWEN35_9B_MODEL_PATH before automatic startup if necessary.

```bash
python -m benchmark.process_eval --trajectory-dir logs/RUN/trajectories --dry-run
python -m benchmark.process_eval --trajectory-dir logs/RUN/trajectories --limit 3
python -m benchmark.process_eval --trajectory-dir logs/RUN/trajectories
python -m benchmark.process_eval --dataset mm_browsecomp --trajectory-dir logs/MM_RUN/trajectories
```

Use --dataset-path for alternate local source JSON/JSONL, --model to select
a registered model, --config for custom YAML, --workers for concurrency,
--output-dir for a separate output directory, and --overwrite to recompute
scores. The default config disables thinking for structured judgments; edit
model_overrides for another model/backend if it does not accept Qwen options.
Model deployment configuration remains in the shared registry.

OmniGAIA: extract verifiable intermediate targets from annotated_solution once,
cache them independently of trajectories, and review/freeze the cache before
comparing methods. The local judge is also the default extractor. MM-BrowseComp:
use the decrypted checklist directly (list or JSON-encoded list). No benchmark
answers or reference cache should be uploaded to a public repository.

The judge sees the benchmark question/reference and shared Main-visible
delegation requests, finish_result, trace_summary and completion action.
Private Sub-Agent traces, oracle state, method-specific state and existing
success labels are not supplied. Alternative valid solution paths are allowed.
Each reference subgoal receives 0/1 with a status, reason and supporting turn
IDs. PS is the mean of per-trajectory achieved fractions, not a reward score.
This is a custom trajectory-based protocol, not the official MM-BrowseComp
answer-only checklist metric.

Output defaults to RUN/process_eval/MODEL:
- details/*.json: per-trajectory results and provenance signature
- scores.csv: all files, status, existing success and process score
- summary.json: macro process score, accuracy on scored trajectories, coverage,
  failures and protocol hash

Failures are not silently scored zero; investigate them before reporting
aggregate results. Nonzero exit status indicates at least one failed file.
Resume reuses successfully scored files only if input/protocol signatures match.
Use the same frozen reference cache for all methods; review the generated
OmniGAIA reference subgoals and validate the judge against stronger independent
models/human annotations before publication. A local 9B judge is a pilot
configuration, not an established gold-standard evaluator.
