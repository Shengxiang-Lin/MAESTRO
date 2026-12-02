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
value_type, unit, evidence (source ID, original field path, quote). The extractor
selects source IDs; Python fills evidence quotes from the original source text. Quotes are
validated against the source, with whitespace and Unicode typography normalized.
Scalar values, units and explicit multipliers (including currency and compound
units) are normalized with exact decimal arithmetic and checked against quoted
source quantities. Recognized quantities labeled as text are promoted to numeric
goals so they cannot bypass numeric comparison.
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
extractor and generation/deployment settings. Reference schema revision 5 invalidates older caches. Every annotated-solution
step/checklist passage must be represented by a goal or an explicit omission;
multiline Step annotations retain the original field path and segment metadata. Manually reviewed cache entries must remain valid against source
passages; changed reference contents invalidate matching trajectory scores.
Do not commit raw benchmark annotations, caches or evaluation outputs.

## Scoring

By default judge_per_goal=true evaluates each objective independently with bounded
shared concurrency, avoiding cross-goal interference. constrained_json=true binds
local vLLM calls to per-request JSON schemas: source IDs and evidence roles are
enumerated, missing values cannot claim achievement, and model configurations
are copied rather than mutated. Other API backends retain validated JSON prompts.
Set judge_per_goal=false for batched judgments; accepted rows are preserved and
only invalid/missing goals are retried. Reference extraction likewise preserves
valid facts and repairs individual invalid facts or uncovered passages.


Only Main-visible reports and shared decisions are provided. Public decision
JSON reasoning is recovered for older Orchestra-o1 logs when the separate
reasoning field is empty; private Sub-Agent traces and hidden thinking are
excluded. The Judge provides correctness, grounding, confirmation, observed
value/unit, supporting/confirmation/conflicting turns and justification.
Python computes score = correctness * grounding * confirmation. All expected values and the final reference answer are withheld from the
observation judge. Python compares numeric quantities with the reference. A
separate short text/date comparison receives only the already-validated fixed
observation and expected value; it cannot change observations or citations.
Comparison reasons are stored separately. Grounding and Main acceptance select evidence_id values attached to eligible
public fields. Python resolves these IDs into real turn IDs, field paths and
original text, avoiding invented/paraphrased quotations. Legacy explicit
quotations are still validated against the actual fields. Requests cannot establish facts, and Sub-Agent reports
cannot count as Main acceptance. A decision at the start of a turn cannot accept
reports returned later in that turn. A cited later conflict without later Main
confirmation zeros confirmation. A unique exact quotation may correct a mistaken
report field/source ID; the originally reported location is retained for audit.
Ambiguous or fabricated quotations are rejected. Numeric goals are
checked with exact decimal equality after compatible unit normalization; no implicit tolerance.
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
Retries include the validation error, actual cited source/field when useful,
and a bounded previous draft (retry_previous_chars defaults to 2000). Errors are
printed as tasks finish. Judge completions default to 4096 tokens to accommodate
structured evidence judgments.

Errors are not scored zero; fix them before reporting aggregates. Nonzero exit
status indicates at least one failed file. Resume reuses only matching
trajectory/reference/protocol signatures. The local 9B judge is a pilot
configuration: calibrate against stronger independent models and human
judgments before publication.

Exact unit checks support explicit scales, currency cents, compatible length/mass
units, percentages and one-unit rate equalities. A bare scalar can use an explicit
unit elsewhere in its quote only when that unit is unambiguous; annotation step
numbers are not facts. Date/time components may be joined by an explicit temporal
verb such as "peaked at"; arbitrary textual paraphrases still require a literal
observed phrase. These checks do not establish semantic entailment or judge
accuracy: review the frozen references and calibrate against independent labels.

Local judgment schemas bound observed values to 512 characters, units to 64,
and reasons to 400. max_evidence_per_goal defaults to 3; cite the latest/strongest
evidence rather than all reports. Numeric evidence candidates require numeric
content, without filtering by the hidden reference value. Failed scoring writes
an explicit error detail, replacing stale successful output; dry runs remain
read-only.

Reference repairs re-extract short exact text spans without retaining an invalid
compound expected value. Punctuation spacing is normalized without changing
content. Currency abbreviations such as `$100M` retain the money dimension;
a scale-only observed unit is completed only when an explicitly monetary
quantity in its cited report proves that same amount. This does not use the
expected amount or apply a numeric tolerance.

Numeric results retain `reported_observed_value` and `reported_observed_unit`
alongside canonical quantities, so saved evidence can be checked again after
unit conversion. Score protocol revision 10 invalidates earlier score caches.

For long histories, opt-in `compact_history_metadata: true` replaces exact
duplicate non-evidence metadata strings longer than 128 characters with
`duplicate_of` pointers to their first original Tn:path. All report and Main
evidence texts and citation IDs remain complete. The default is false.

Text comparison revision 3 uses deterministic normalized equality and optional
CJK spelling annotations on otherwise identical Latin names. It compares the
16 compass directions explicitly (ESE is distinct from SE); other entity aliases
remain semantic model judgments. Paired single/double quotation delimiters are
normalized for provenance without removing possessive apostrophes. Citation
retry hints use only observed values and real report fields, never gold values;
suggestions still require the normal evidence validation.

Independent per-goal evaluation defaults to `evidence_bound_repair: true`.
After ordinary observation retries fail, a separate blinded request selects
immutable public source fields (text goals) or actual quantities parsed from
those fields (numeric goals). It cannot write a new observed value. Report
support and later Main acceptance are still validated. Main-only observations
have zero report grounding. Null observations explicitly represent missing
facts. API/format failures still propagate as evaluation errors. Rows retain
`evaluation_path`, `initial_evaluation_error`, `selected_observation_id`, and
`observation_source_id` for review. Completion coverage measures valid output,
not semantic judge accuracy. Set the option false to disable this repair path.
