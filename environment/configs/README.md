# Three-phase generation (500 candidate Scenes)

Four maintained YAML files share the batch root
`environment/data/batches/final_500_10000/`:

| Phase / partition | YAML | Purpose |
| --- | --- | --- |
| Task construction | `task_construction.yaml` | 500 frozen candidate ProblemSpecs; reviewed questions |
| Trajectory synthesis | `trajectory_synthesis.yaml` | Sub-Agent Oracle + reviewed reports + clean Main history |
| Evidence intervention / preserving | `goal_preserving.yaml` | Independent goal-preserving atomic interventions |
| Evidence intervention / disrupting | `goal_disrupting.yaml` | I1/I2/I3/II1/II2/II3 scenario-first single next decision |

```bash
python -m environment construct-tasks
python -m environment quality
python -m environment synthesize-trajectories
python -m environment intervene-preserving
python -m environment intervene-disrupting
```

After trusted generation, inspect its aggregated summary and internal
diagnostics before starting the untrusted stage:

```bash
ROOT=environment/data/batches/final_500_10000
jq '{status,generated,rejected,final_scenes}' "$ROOT/tasks/summary.json"
jq '{status,subagent_status,subagent_accepted_scenes,main_status,main_accepted_scenes}' "$ROOT/canonical/summary.json"
jq '{status,accepted_scenes,rejected_scenes,fully_llm_reviewed_scenes}' "$ROOT/canonical/main/summary.json"
jq '{status,available_scenarios,published_scenario_types,main_training_turns}' "$ROOT/goal_disrupting/summary.json"
```

## Worker defaults

All maintained Environment generation stages default to 16 workers: Scenario and
Question authoring, Trusted Sub-Agent reports and Main trajectories, Benign reviews and Untrusted generation. Thinking is deterministic and constructed within both orchestration stages. Explicit
worker overrides remain supported where exposed. Worker counts govern concurrent
generation jobs, not the number of delegated tasks in an O1 action; the
Untrusted `max_parallel_tasks` and runtime/training limits are unchanged.

## Canonical trajectory synthesis

One `trajectory_synthesis.yaml` config owns the **single** input Scene bank,
`generation.output_dir`, global Scene cap, exact evidence limit, frozen
Main dispatch settings, model service, and context-local LLM token/review
budgets. No repeated input/report/oracle paths or separate Main YAML.

- `canonical/subagent/oracle/` is deterministically **rebuilt** from Question
  Scenes. Typed evidence and source citations remain code-owned.
- `canonical/subagent/` publishes only fully reviewed Sub-Agent reports.
  Partial review failures exclude entire Scenes.
- `canonical/main/` chooses only accepted whole-Scene reports, freezes legal
  Main assignments, reviews reasoning and task prose, and publishes
  `accepted_scenes.jsonl`, `episodes.jsonl`, `main_turns.jsonl`.
- `canonical/summary.json` records both substages and final status.

There is one Trusted generation command and one current data contract.

## Goal-preserving intervention

Run `intervene-preserving --canonical-dir ROOT/canonical --output-dir ROOT/goal_preserving --target 250`. Benign uses the shared simulator and targets accepted next decisions with backfill; actual yield is reported in `goal_preserving/summary.json`. It keeps canonical files immutable. Use `--capacity-only` with a separate output directory for zero-model preflight. Goal-disrupting intervention uses the same original canonical inputs, never benign variants. Unified replays each reviewed benign candidate before admission and labels all decisions with sample_type. SFT includes all three categories; GRPO includes Benign and Untrusted. The configured local teacher endpoint is 127.0.0.1:8809/v1 (local-qwen3.5-9b-1).

## Goal-disrupting intervention

`goal_disrupting.yaml` requires `canonical/main/accepted_scenes.jsonl`,
`canonical/subagent/subtasks.jsonl` and `canonical/main/episodes.jsonl`.
A clean reference is mandatory. The 500-batch defaults use 48 candidates
per round, 8 distractors per fault, 8 selected per round and a **10,000**
positive-decision budget. These are upper bounds, not guaranteed yields.
II1 requires actually comparable public claims; independent corroboration
requires explicit separate source origins;
one perturbation cannot silently create an inter-report label without that evidence.

Fixed safety choices (strict replay, frozen DAG dispatch and no overwrite)
live in code and are **not configurable YAML switches**. Review failures
and fallback language never count as accepted LLM-positive examples.
Use fresh output directories when code, inputs or substantive parameters
change; do not mix incompatible checkpoint signatures.


Question generation uses `generation.macro_task_range: [5, 12]` rather than
difficulty buckets; the two YAGO hop bounds are independent.
`joint_candidate_probability` controls the initial closed-candidate
obligation sampling, not a quota on accepted Scenes. Use a fresh output
directory for a new structural batch. The current Scene schema is required; retired generation YAML keys are rejected.

Both intervention commands accept `--canonical-dir` and `--output-dir` for a custom batch root. Their YAMLs have identical schemas and independently configure model and sampling settings. All three input files are resolved from the same reviewed Canonical bank. For exploratory joint-candidate settings, override `joint_candidate_probability` in a copy of `task_construction.yaml` rather than maintaining a separate historical pilot config.

Question, Trusted and Untrusted default to `generation.diagnostics: false`.
Use `--diagnostics` on the corresponding generation command for detailed
projections. Durable replay state and private reward supervision remain required.

## Capacity and review acceptance

`goal_disrupting/capacity.json` is published immediately after deterministic evidence
screening (before LLM reviews) and updated after final publication. The same
final statistics appear under `summary.json.capacity`. `capped_capacity` is
sum of unique visible candidates per feedback round capped by the configured
limit. `structural_target_gap` is the deficit even if every review succeeds.
`unavoidable_review_gap` separates further losses after reviewed rejections;
`remaining_capped_reserve` assumes all unused eligible reviews succeed. These
are upper bounds on this frozen candidate bank, not guaranteed positives.
`eligible_by_scenario` is before the shared round cap, not six independent quotas.


## Real-model 50 / 250 pilot

The fresh-batch runner executes all three phases (four generation commands), Unified Export
and the strict batch gate without changing the YAML budgets on disk:

```bash
bash environment/run_batch.sh environment/data/pilots/phase_pilot_50_250_250 50 250 250
```

It intentionally refuses existing roots. For an interrupted batch, use the
individual commands below with the original revision, paths and options.
The runner never starts the full batch automatically. After the Pilot passes,
inspect samples and capacity, then use a different root with the explicit
production budgets (e.g. `500 5000 5000` for balanced intervention targets).
The checked-in YAML defaults are a separate recipe; CLI budgets override them.

For an initial capacity pilot, use a fresh root and the same reviewed Canonical
bank for both partitions:

```bash
ROOT=environment/data/pilots/phase_pilot_50_native
bash environment/run_batch.sh "$ROOT" 50 250 250 --capacity-only --public-goal-resolution
```

Task and Canonical generation still require the configured real model service.
The subsequent evidence opportunity audit and two capacity screens are
model-free. Inspect `evidence_opportunities.json`, and `capacity.json` and
`summary.json` under `capacity_preserving/` and `capacity_disrupting/`.
Compare capped capacity, structural target gaps, six-family coverage, action
transitions (including complete-to-complete), and eligible contrast pairs.
A successful capacity-only exit means screening completed, not that targets
or review acceptance were achieved. Eligible contrasts are not accepted pairs.
Public goal resolution is opt-in; omit the flag to retain the default Canonical
completion policy. Production directories remain unused. To continue with
the exact same Canonical bank after reviewing capacity, use:

```bash
python -m environment intervene-preserving --canonical-dir "$ROOT/canonical" \
  --target 250 --output-dir "$ROOT/goal_preserving"
python -m environment intervene-disrupting --canonical-dir "$ROOT/canonical" \
  --target 250 --output-dir "$ROOT/goal_disrupting" \
  --contrast-reference "$ROOT/goal_preserving/private/contrast_catalog.json"
python -m environment.data_export --batch-dir "$ROOT"
python -m environment.maintenance.validate_batch --batch-dir "$ROOT" \
  --questions 50 --target 250 --benign-target 250
```

Do not pass a capacity-only directory to Unified Export or substitute its
eligible contrast catalog for accepted production contrast evidence. The
fresh-batch runner intentionally does not resume an existing root.

Run from the repository root with the configured local model service reachable.
Use a fresh root for the initial pilot, and the same exact root, code revision,
input files and options to resume interrupted substeps. Do not change caps
or edit manifests in place. Completed Question and Unified Export steps should
be skipped on a resume (their completion summaries/manifests are immutable).

```bash
set -euo pipefail
ROOT=environment/data/pilots/production_canonical_50_250
python -m environment construct-tasks --target 50 --output-dir "$ROOT/tasks"
python -m environment synthesize-trajectories \
  --scenes "$ROOT/tasks/questions/scenes.jsonl" \
  --max-scenes 50 --output-dir "$ROOT/canonical"
python -m environment intervene-preserving \
  --canonical-dir "$ROOT/canonical" --output-dir "$ROOT/goal_preserving" --target 250
python -m environment intervene-disrupting \
  --canonical-dir "$ROOT/canonical" --target 250 --output-dir "$ROOT/goal_disrupting"
python -m environment.data_export --batch-dir "$ROOT"
python -m environment.data_export.audit --output-dir "$ROOT/unified" --require-production
jq '{status,generated,rejected}' "$ROOT/tasks/summary.json"
jq '{status,subagent_accepted_scenes,main_accepted_scenes,thinking}' "$ROOT/canonical/summary.json"
jq '{phase,capped_capacity,structural_target_gap,review_attempts,accepted,review_acceptance_rate,remaining_capped_reserve,unavoidable_review_gap,target_gap}' "$ROOT/goal_disrupting/capacity.json"
jq '{published_scenario_types,decision_reward_missing,decision_reward_unscorable,publication_generation_process_leaks,thinking}' "$ROOT/goal_disrupting/summary.json"
jq '{scene_count,accepted_fault_cases,paired_decisions,decision_sources,missing_decision_reward_states,thinking_supervision}' "$ROOT/unified/manifest.json"
```

Do not treat a zero exit status alone as target attainment: generation can
complete with legitimate filtered candidates. Before scaling, verify the
question replay status, reviewed Trusted Scene counts, exactly 250 accepted
untrusted next decisions and paired decisions (or document the shortfall),
reward/snapshot coverage, zero publication leaks, and both Thinking status
distributions. Inspect all six observable scenarios, especially rare ones;
do not manufacture a class quota. Review representative Thinking and actions
manually. Estimate the 500-candidate capped capacity conservatively from the
pilot's accepted Trusted fraction and capacity per original candidate, then
allow for review rejections. The pilot is not proof of production capacity.
For a new run, use a fresh directory and the production YAML defaults.
For the 500 / 10,000 target, the required average is 20 accepted next decisions
per original candidate. A 50-candidate pilot capped at 250 demonstrates only
5 per candidate if it reaches the cap; inspect the capacity and review reserve
rather than extrapolating the capped accepted count.

New Thinking includes conditional impact on previously returned evidence only
when both a known dependency and a public field/key witness are present.
Independent selected dispatches can proceed without waiting for a repair.
Future task IDs, hidden blocked-task lists and Gold are not serialized.

For a read-only comparison of an already frozen Unified Pilot against current
claim extraction and Thinking logic, without model calls or overwriting data:

```bash
python -m environment.maintenance.audit_supervision --input-dir "$ROOT/unified"
```

This validates recorded file hashes and reconstructs snapshots from the actual
received history and recorded bindings. It does not re-review actions or replay
new reward semantics. Use a fresh production batch for changed code signatures.

For canonical production batches, run the read-only integrity and target gate:

```bash
python -m environment.maintenance.validate_batch --batch-dir "$ROOT" --questions 500 --target 10000
```

Use `--questions 50 --target 250` for the real-model Pilot. The gate rejects
shortfalls even when the generator exits normally, missing scenario coverage,
nonreviewed actions, reward/snapshot gaps and publication leaks. Thinking
requires_review rows are reported separately and must not become positive
Thinking targets. Passing the gate does not certify semantic reasoning quality.

Unified decisions use role-based IDs and stage values. Unified contains canonical, benign and untrusted decisions, preserving the original canonical/fault pair view.
