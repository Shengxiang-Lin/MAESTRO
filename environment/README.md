# MAESTRO evidence-generation environment

The maintained data workflow has **three logical stages and three YAMLs**:

| Stage | Command | Canonical YAML | Output |
| --- | --- | --- | --- |
| 1. Question | `generate-questions` | `questions.yaml` | `stage1/` |
| 2. Trusted | `generate-trusted` | `trusted.yaml` | `trusted/` |
| 3. Untrusted | `generate-untrusted-turns` | `untrusted.yaml` | `untrusted/` |

Stage 1 builds an executable Scene, World and Macro DAG. **One trusted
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
python -m environment.data_export --batch-dir environment/data/batches/candidate_500
```

`quality` is a read-only Stage-1 audit, not a fourth generation stage.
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
diagnostics. Under `candidate_500/trusted/` they publish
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

The canonical data exporter still writes historical `stage3`/`stage4`
decision IDs and view filenames to preserve existing training adapters and
paired Clean Reference identities. Those **dataset schema labels** should
not be mistaken for current generation stage numbering. Training/evaluation
splits must be disjoint by Scene.

The unified exporter requires the matching accepted Trusted Scene bank and reviewed
Sub-Agent reports, publishes private claim/evidence products in one pass, and
rejects mismatched renderer hashes. Historical sidecar-attachment commands and
the standalone DA-GRPO converter are retired. Use new output directories for new runs.

For all default settings, see [configs/README.md](configs/README.md).
