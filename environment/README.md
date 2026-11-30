# MAESTRO evidence-generation environment

The maintained data workflow has **three logical stages and three YAMLs**:

| Stage | Command | Canonical YAML | Output |
| --- | --- | --- | --- |
| Question | `generate-questions` | `questions.yaml` | `question/` |
| Trusted | `generate-trusted` | `trusted.yaml` | `trusted/` |
| Untrusted | `generate-untrusted-turns` | `untrusted.yaml` | `untrusted/` |

Question generation builds an executable Scene, World and Macro DAG. **One trusted
stage** then runs the deterministic Macro Oracle, generates independently
reviewed Sub-Agent feedback and builds fully reviewed, dependency-safe clean
Main trajectories. The untrusted stage changes only the newest feedback batch
of an accepted clean trajectory, identifies a genuinely Main-observable
I1/I2/I3/II1/II2/II3 issue, and publishes one independently reviewed next decision.

## Run a canonical 500-candidate batch

From the repository root, with the YAGO corpus and the local
`local-qwen3.5-9b` OpenAI-compatible endpoint at
`http://127.0.0.1:8807/v1` available:

```bash
python -m environment generate-questions
python -m environment quality
python -m environment generate-trusted
python -m environment generate-untrusted-turns
python -m environment.data_export --batch-dir environment/data/batches/final_500_10000
```

`quality` is a read-only Question audit, not a fourth generation stage.
Inspect each `summary.json` and accepted counts before proceeding.
A target of 500 is the candidate-ProblemSpec cap, not a guaranteed number
of accepted reviewed Scenes. Untrusted `target_main_turns` is a positive
decision budget, not a promise of eventual global recovery.

## Generation layout

```text
environment/
  generate_question/    # Task/World/MacroGraph authoring and verification
  trusted/
    config.py            # sole trusted YAML schema
    generate.py          # one-command trusted Stage orchestration
    subagent/            # Oracle and reviewed Sub-Agent reports
    main/                # frozen dispatch, reviewed clean Main Episodes
  untrusted/             # one atomic fault, observable issue, next Main action
  authoring/clients.py   # shared LLM Author/Critic client construction
  data_export/           # clean/fault decision views + same-round pairs
```

`trusted/subagent/` and `trusted/main/` are **internal steps of the same
trusted stage**, not separately configured public workflow stages. Their
private journals stay separate for checkpoint/resume and strict rejection
diagnostics. Under `final_500_10000/trusted/` they publish
`subagent/subtasks.jsonl` and `main/{episodes,main_turns,accepted_scenes}.jsonl`.
The untrusted stage requires these exact reviewed outputs, and independently
replays deterministic evidence to verify the clean reference.

## Shared LLM framework, different review contracts

`environment.authoring.clients.review_clients()` constructs the same
OpenAI-compatible Author and independent Critic transport for the trusted
Sub-Agent and Main contexts, with separate temperature/token budgets.
The low-level JSON transport already serves the question and untrusted
generation routines. **Prompt and Guard logic remain context-specific**:

- Sub-Agent review must preserve the exact operator WorkProduct, values,
  associations and source FactRefs.
- Main review must preserve the frozen DAG routing, task scope, authorized
  tools and only Main-visible evidence.
- Untrusted review must preserve the actual injected fault and cannot
  fabricate a public witness or expose private Oracle labels.

No fallback or template output is promoted to a reviewed LLM positive.
Both trusted internal steps retain their independent Author/Critic logs.
Do not resume old code-signature journals after this refactor; use a fresh
output directory.

The canonical data exporter writes `views/decision_pairs.jsonl` and compact
supervision metadata. Source subsets are filters on `decisions.jsonl`. Stable
historical internal decision IDs and pair-field identifiers are unchanged
for existing training adapters; output paths use functional names. Training/evaluation
splits must be disjoint by Scene.

The unified exporter requires the matching accepted Trusted Scene bank and reviewed
Sub-Agent reports, publishes private claim/evidence products in one pass, and
rejects mismatched renderer hashes. Historical sidecar-attachment commands and
the standalone DA-GRPO converter are retired. Use new output directories for new runs.

For all default settings, see [configs/README.md](configs/README.md).

## Final dataset target

The default batch root is `environment/data/batches/final_500_10000/`. The question candidate budget is 500, Trusted consumes up to 500 accepted Scenes, and Untrusted targets exactly 10,000 accepted next decisions (not 10,000 full recovery trajectories). Check `main_training_turns` and `global_target_main_turns` before exporting. Each accepted fault Case links its clean Case by `clean_case_id` and stores the faulty prefix plus next action in `untrusted.episode`; the decision pair view links the same Scene and round. Several fault Cases may share one clean episode. Use a fresh batch root; numbered legacy generation paths are not resumed under the new layout.

## Production outputs and diagnostics

Untrusted generation publishes only required public labels, evaluator state,
replay inputs, journals and concise summary by default. Enable
`--diagnostics` (or YAML `generation.diagnostics: true`) for additional
engineering views in `private/diagnostics/`. The choice is frozen in the
run manifest; use a fresh output directory when changing it. Canonical
unified export and Thinking construction continue to verify the required
files. Use `python -m environment.data_export.supervision_quality` for
read-only supervision statistics; the temporary Pilot retry CLI is retired.
Schema and manifest versions remain intentional compatibility contracts.

## Stage-owned Thinking supervision

Trusted Main and Untrusted each publish a compact Thinking sidecar after reviewed decisions. Unified Export joins them by decision ID and verifies exact prompt/action hashes. Stage 1/Stage 2 sample selection belongs in train_maestro. The 10,000 target is a reviewed next-decision budget, not guaranteed yield; inspect the published gap and scenario coverage before training.

## Offline maintenance

`environment/maintenance/` contains explicit legacy-bank maintenance tools:
reference-bank combination, exact prompt inspection, and archived Thinking.
They are not canonical generation stages, are not called by the three YAML
workflows, and must not overwrite frozen source data. For retired module paths,
use the matching historical Git revision. New batches construct Thinking within
Trusted and Untrusted and do not need these maintenance tools.

### Naming contract

Environment Stage 1 is Question, Stage 2 is Trusted (Sub-Agent and Main), and
Stage 3 is Untrusted (evidence simulation, feedback review, Main review).
Unified Export is not a fourth generation stage. Runtime functions, errors and
progress use role names. Existing v1 serialized identity prefixes such as
`stage3:` (trusted) and `stage4:` (untrusted), and legacy paired-view fields,
are compatibility identifiers, not the current stage numbers. Do not renumber
frozen records or reuse their output directories after code signature changes.
