# Environment production configuration

Four maintained YAMLs share the default batch root
`environment/data/batches/final_500_10000/`. The three functional generation
phases use one Canonical bank and two independently reviewed intervention banks.

| Phase / partition | YAML | Default budget |
| --- | --- | ---: |
| Task construction | `task_construction.yaml` | 500 candidate questions |
| Canonical trajectory synthesis | `trajectory_synthesis.yaml` | Up to 500 accepted Scenes |
| Goal-preserving intervention | `goal_preserving.yaml` | 5,000 reviewed next decisions |
| Goal-disrupting intervention | `goal_disrupting.yaml` | 5,000 reviewed next decisions |

All generation stages use 16 workers by default. Intervention workers govern
concurrent generation jobs, not the number of tasks per Main action
(`max_parallel_tasks: 4`). Both intervention YAMLs use the same sampling
budgets, including 48 candidates per feedback round, 8 distractors per fault,
and 8 selected per round. Model endpoints remain independently configurable.

## Running a batch

The runner validates the current configuration, YAGO source inventory, and
required Author/Critic service model IDs before creating a fresh batch root.
Use `python -m environment.maintenance.preflight --questions 50` for the same
read-only preflight. Add `--capacity-only` to omit intervention service probes.


Run from the repository root. Use a fresh directory for each production
recipe, and keep the same code revision, options and input hashes when
resuming a stage.

```bash
# First complete a real-model pilot.
bash environment/run_batch.sh environment/data/pilots/production_verified_50 50 250 250

# Full production only after pilot acceptance.
bash environment/run_batch.sh environment/data/batches/final_500_10000 500 5000 5000
```

Use `--parallel-interventions` when model services have capacity. Both
intervention commands consume only the shared reviewed Canonical bank.
Serial and parallel execution use identical selection rules and differ only
in scheduling; model review can remain nondeterministic.

Use `--capacity-only` on a fresh root to run task and Canonical generation
followed by model-free capacity screening. This mode does not publish
intervention training decisions or export a Unified dataset.

```bash
bash environment/run_batch.sh environment/data/pilots/production_capacity_50 50 250 250 --capacity-only
```

The shared typed goal policy and strict replay are fixed, not configurable
compatibility switches. See [Environment README](../README.md) for the
production contract, independent stage commands, replay and diagnostic details.

## Default stage commands

The same budgets are available through the individual YAML-backed commands:

```bash
ROOT=environment/data/batches/final_500_10000
python -m environment construct-tasks
python -m environment synthesize-trajectories
python -m environment intervene-preserving
python -m environment intervene-disrupting
python -m environment.data_export --batch-dir "$ROOT" --summary
python -m environment.maintenance.validate_batch \
  --batch-dir "$ROOT" --questions 500 --disrupting-target 5000 --preserving-target 5000 \
  --output "$ROOT/acceptance.json"
```

Each stage consumes accepted inputs only. Both intervention commands resolve
all three input files from `--canonical-dir`:
`main/accepted_scenes.jsonl`, `subagent/subtasks.jsonl`, and
`main/episodes.jsonl`. Override the output path and target explicitly for
a custom batch. Existing stage directories can resume only with matching
signed inputs/settings; the fresh-batch runner intentionally refuses an
existing root.

## Capacity, review and diagnostics

The configured positive-decision targets are not guaranteed yields. Inspect
both partitions' `capacity.json` and `summary.json`. In particular,
`capped_capacity` is a pre-review upper bound and `structural_target_gap`
is a shortfall even if every eligible review succeeds. After review,
`remaining_capped_reserve`, `unavoidable_review_gap`, `target_gap` and
`review_acceptance_rate` distinguish structural limits from review losses.
Six scenario counts are not independent quotas.

Optional diagnostic projections default to disabled. Use `--diagnostics`
where exposed; signed journals, reward states and claim snapshots are
required regardless. Capacity directories are never publishable training
banks. The strict gate checks both exact partition targets, reviewed actions,
scenario coverage, reward replay and publication integrity. Acceptance uses
the same explicit reviewed Main-action mode set as SFT and GRPO. The report
includes `supervision_readiness_by_source` with actual completion ratios,
reviewed Thinking eligibility and pending-review reasons. These counts are
pre-split diagnostics, not final training admission or sampling counts. The
gate does not replace manual inspection of Thinking and action quality.

Unified retains canonical decisions as reference data. The default SFT and
GRPO recipes sample the two reviewed intervention sources; canonical rows
are not SFT positives unless explicitly enabled. Scene splits and training
sampling are owned by the training layer.

All production Environment Author/Critic requests explicitly disable model-native
Thinking (`enable_thinking: false`) in the four YAML files. Question/Scenario
use 2048 output tokens; Sub-Agent/Main use 4096. This is independent of the
structured Thinking supervision constructed for accepted decisions. Do not enable
model-native Thinking during Environment production. Preflight sends a real JSON completion for each
unique endpoint/model/Thinking/budget/timeout policy after checking the inventory.
The probe consumes a small model request; it does not publish training data.
Question review aborts on three consecutive backend-only rejected questions;
semantic Guard/Critic rejections are not a system-failure trigger. A fresh batch
root is required after changing review generation settings.
