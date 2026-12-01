# Offline trajectory process evaluation

Run from the repository root. No original trajectories are modified and no
agents or tools are rerun. The evaluator uses the shared model registry.
Default Judge: local-qwen3.5-9b (port 8807, GPU 2). To reuse the existing
GPU 1 deployment, select local-qwen3.5-9b-1 (port 8809) explicitly.
Set QWEN35_9B_MODEL_PATH if automatic startup is needed.

## Workflow

```bash
RUN=logs/RUN/trajectories
python -m benchmark.process_eval --trajectory-dir "$RUN" --dry-run
python -m benchmark.process_eval --trajectory-dir "$RUN" --model local-qwen3.5-9b-1 --limit 3 --references-only
python -m benchmark.process_eval --trajectory-dir "$RUN" --model local-qwen3.5-9b-1 --limit 3 --require-cached-references
```

For a different dataset, add --dataset mm_browsecomp. Source JSON/JSONL can be
overridden with --dataset-path; MM-BrowseComp requires decrypted local data.
Use --references-only on the full common task set to build references first;
review/freeze that cache before scoring all methods with
--require-cached-references. A dry run checks cached references if available,
but makes no model calls. A missing frozen reference is an error.

## Reference construction

OmniGAIA: use annotated_solution and sources_json, including key_information.
MM-BrowseComp: use checklist and source; every checklist passage must be
accounted for in extracted goals or an explicit omission. This is a custom
normalized trajectory metric, not the official MM-BrowseComp checklist score.

Both datasets produce structured goals: objective, concrete expected_value,
value_type, unit, evidence (source ID, original field path, quote). Quotes are
validated against the source, and expected values must appear in those quotes.
Exact duplicate objectives and placeholder values are rejected. The extractor
is instructed to exclude tool-specific actions and redundant final-answer-only
items, allow alternative paths, and record unverifiable items rather than
invent facts. Semantic redundancy, relevance and quote entailment still require
review; textual provenance checks alone do not establish semantic validity.
Omissions are retained in reference caches and scored detail files, not counted
as failed goals; report omissions and inspect reference coverage before use.

The extraction model is configurable independently through reference_model or
--reference-model; null follows the selected Judge. For cross-Judge comparison,
pin the same reference_model, reference_model_overrides and other extraction
settings, and reuse the same frozen cache. Set reference_model_overrides to {}
or provider-specific settings when changing model families; null inherits the
Judge's overrides. Reference extraction defaults to two concurrent requests and
8192 completion tokens. Cache keys include source data, prompt, schema revision,
extractor and generation/deployment settings. Old unstructured caches are not
reused. Manually reviewed cache entries must remain valid against source
passages; changed reference contents invalidate matching trajectory scores.
Do not commit raw benchmark annotations, caches or evaluation outputs.

## Scoring

Only Main-visible reports and shared decisions are provided. Public decision
JSON reasoning is recovered for older Orchestra-o1 logs when the separate
reasoning field is empty; private Sub-Agent traces and hidden thinking are
excluded. The Judge provides correctness, grounding, confirmation, observed
value/unit, supporting/confirmation/conflicting turns and justification.
Python computes score = correctness * grounding * confirmation. A cited later
conflict without later confirmation zeros confirmation. Numeric goals are
checked with exact decimal equality in reference units; no implicit tolerance.
The Judge may normalize an exact unit conversion or task-required rounding;
programmatic equality validates the returned value, not extraction fidelity.
No existing success label is given to the Judge.

Outputs default to RUN/process_eval/MODEL:
- details/*.json: per-trajectory structured references, omissions and judgments
- scores.csv: file, task ID, status, existing success and process score
- summary.json: macro process score, accuracy on scored trajectories, coverage,
  failures and protocol hash

Use --output-dir for a separate run, --workers for concurrency, --overwrite to
recompute scores (not references), --config for custom YAML. Reference-only
runs print preparation results and do not overwrite scoring summaries.
Errors are not scored zero; fix them before reporting aggregates. Nonzero exit
status indicates at least one failed file. Resume reuses only matching
trajectory/reference/protocol signatures. The local 9B judge is a pilot
configuration: calibrate against stronger independent models and human
judgments before publication.
