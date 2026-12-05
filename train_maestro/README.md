# MAESTRO training

Two stages use the same configured base model and compatible LoRA projections:

1. **Evidence-aware Orchestration SFT**: train LoRA on each independently reviewed Decision, with native Thinking and complete reference Action JSON, using separately normalized Reasoning and Action token NLL. No counterfactual ranking, paired sampling, auxiliary heads or teacher API.
2. **Global Recovery-aware GRPO**: initialize the same LoRA from Stage1, optimize one-round Orchestra-o1 actions using Unsloth + TRL GRPOTrainer + vLLM. The Global Judge alone sees the private evaluation context. This is a one-step reward, not executed trajectory return.

See [Stage1](evidence/README.md) and [run instructions](run/README.md). The pure Global GRPO control is still available through the explicit Stage2-only commands with no Stage1 adapter. Old report-level Belief and RiskKV experiments are retired; retrieve historical code from Git history if needed.

Default Stage2 reward: 0.10 format + 0.15 task/tool + 0.35 evidence awareness + 0.40 global orchestration. Semantic scores are 0–10; invalid O1 structure gets -1. Severity is diagnostic only: valid candidates receive the direct weighted score, without caps or additional penalties. The evaluator separates visible evidence from private source truth, accepts alternative feasible task decompositions, and assesses actual one-step scheduling opportunities. Use fresh v8 caches and checkpoints; do not resume earlier Judge GRPO runs.

Old hybrid, deterministic and DA reward routes are retired from this trainer; independent baselines and Environment audit code are unchanged.

Stage1 uses reviewed goal-preserving and goal-disrupting decisions with valid Thinking and Action; it may explicitly include reviewed Canonical lifecycle decisions (`data.sft_include_canonical: true`). Stage2 independently uses reviewed scorable goal-preserving and goal-disrupting decisions, regardless of Stage1 exclusions. Canonical decisions remain references for GRPO. Both read the immutable Unified export and use the same Scene-level split. Run `pipeline.sh stage1-data` and `pipeline.sh stage2-data` independently. Stage1 outputs JSONL, Stage2 outputs Parquet plus evaluator-only private sidecars. Warm-start verifies matching Unified manifest and Scene split.


## CPU-only integration smoke

The orchestration CI generates a four-scene template pilot, copies only the frozen
Unified directory into an isolated temporary directory, and runs the actual SFT
and GRPO exporters plus runtime evaluator-context construction. Template data are
explicitly rejected by the normal reviewed-only selection; the test alone admits
its offline fixtures to exercise the serialization interfaces. It does not use
an LLM, GPU, tokenizer or real training. No fixture training artifacts are kept.

```bash
python -m environment.tests.orchestration_smoke --count 4 --output-dir /tmp/maestro-pilot
python -m train_maestro.tests.unified_training_smoke --source-dir /tmp/maestro-pilot/unified --report /tmp/maestro-pilot/training_smoke_summary.json
```

## Preferred Stage2 backend: verl V1 Separate Async + Hybrid Switching

Use `bash train_maestro/run/pipeline.sh verl-stage2 qwen3-8b` for the two-stage
method, or `verl-grpo qwen3-8b` for its base-only control. This is the native
V1 trainer, not a new synchronous implementation. The older TRL commands
remain available for reproducing historical runs. See [verl setup and smoke
test](policy/verl_backend/README.md). GPU/kernel and hybrid LoRA parity must
be validated before full training.

## Native asynchronous Stage 2 (historical TRL profile)

Uses official native TRL AsyncGRPO with PEFT BF16 LoRA. The stable API (1.18+)
and experimental API (1.15+) are selected by installed configuration capabilities.
The existing TRL 1.15.0 / vLLM 0.27.1 pair can pass interface preflight without
upgrading packages. Run async-check first. Neither profile imports Unsloth.
The pinned requirements below are optional for a fresh stable-profile environment;
do not upgrade an active synchronous training environment:

    python -m pip install -r train_maestro/requirements-async.txt
    python -m pip check

The stable trainer loads architecture-specific attention kernels from the Hub
(Blackwell: FA4). Experimental TRL 1.15 hardcodes FA3, which may fail on
Blackwell / RTX 6000D. A successful async-check does not validate CUDA kernels;
if FA3 fails, prefer upgrading TRL to a stable FA4-capable release rather than
patching the attention implementation. Both vLLM 0.27.1 and 0.32.0 require one
API server when dynamic LoRA loading is enabled.
Use the same local model and prepared Stage 2 data as the synchronous YAML.
Set the Judge API key (DASHSCOPE_API_KEY by default) in the shell.

    bash train_maestro/run/pipeline.sh async-check
    bash train_maestro/run/pipeline.sh async-pilot

Pilot defaults: 32 input prompts, 5 optimizer steps, 32 concurrent rollouts, GPU 0 rollout and GPU 1
training, port 8001, output workspace/maestro/checkpoints/stage2-global-v8-async-pilot.
The launcher checks physical GPU indices and refuses GPUs with active compute processes.
Do not launch on GPUs already occupied by the synchronous job. Outputs and
Judge caches are separate. A completed or failed output directory is not reused.
Pass --output-dir for retries. The launcher manages its own vLLM process only.

    nohup bash train_maestro/run/pipeline.sh async-grpo > logs/stage2_async_grpo_c32.log 2>&1 &

Full training defaults: 1 epoch, 32 concurrent rollouts (also vLLM max_num_seqs),
GPU 0 rollout / GPU 1 learner, max_staleness=1, 8 generations, grad accumulation 8.
Default full-run output is workspace/maestro/checkpoints/stage2-global-v8-async-c32;
other concurrency settings use -async-c<N>. Existing v7 outputs remain untouched.
Use a fresh --output-dir for another run of the same concurrency. This is a fresh
base-model run, not checkpoint resume. The native optimizer-step ceiling remains
unchanged; line-oriented [MAESTRO/Async progress] reports the actual consumed
prompt-group count (including native dropped groups on stable TRL), distinct
trained and dropped-only groups, optimizer step, elapsed time and ETA estimated
after the first step. Explicit --max-steps uses step-based progress instead.
The regular Trainer metric dictionaries remain in the log.

Optional topology, pending GPU validation: --rollout-gpus 0 --train-gpus 1,2
or --rollout-gpus 0,1 --train-gpus 2,3. Multiple rollout GPUs use tensor
parallelism (not replicas); multiple training GPUs use replicated data parallel.
Do not assume multi-GPU memory sharding or scaling. Use --help for all overrides.

The profile uses the existing v8 evaluator and strict full-group alignment,
official versioned LoRA sync, max_staleness=1, clipped objective, epsilon
0.2/0.28, no reference KL. Stable profile additionally enables importance-ratio
masking and disables score centering; experimental profile instead uses
upstream max_inflight_tasks and bounded queue with ordinary clipped ratios.
Both use
constant LR 5e-6, token-budget packing. These are explicit pilot choices,
not an exact reproduction of the synchronous DAPO+KL objective. The trainer
may drop zero-variance groups or stale samples; optimizer steps do not map
one-to-one to prompts. No custom sampling, loss or queue implementation.
Stable async drops an entire group with eight zero placeholders when the Judge exhausts its retries; no candidate in that group is used for training. Diagnostic fields are optional; all three numeric scores remain mandatory. The audit excludes skipped groups from reward statistics, although native rollout reward metrics include the zero placeholders. Experimental async and synchronous trainers remain fail-fast for exhausted Judge requests. Checkpoints are saved every 10 optimizer steps (two retained); async launch does not yet implement resume.
The diagnostics record *scored* groups, not necessarily trained groups
(trainer_step is null in the child worker).

Compare scored groups, trained samples/tokens, dropped groups, reward metrics,
perf/step_s, perf/rollout_wait_s, perf/fwd_bwd_s, perf/weight_sync_s,
sampling/masked_mean and downstream orchestration success on identical held-out
tasks. Do not compare optimizer-step time alone. Native kernels, weight sync,
memory and distributed paths require real GPU validation.

    python -m train_maestro.data.audit_rewards --input workspace/maestro/checkpoints/stage2-global-v8-async-pilot
    python -m train_maestro.data.audit_judge_usage --cache workspace/maestro/checkpoints/stage2-global-v8-async-pilot/judge_cache_v8.jsonl

Stage1 experiment defaults and model profiles live in `evidence/config.yaml`;
use `run/pipeline.sh evidence-train PROFILE --background` for automatic paths
and log naming. See [run instructions](run/README.md).

The Global Judge consumes explicit decision-time claim relations/dependencies and witness-bound repair scopes in addition to historical assessment and remaining semantic work. Stage2 preparation independently audits the frozen typed WorkProducts against Scene contracts; it does not expose their raw values or fault identities to the policy or Judge. The scalar reward weights are unchanged.

### Intervention-only training subsets

The YAML `data` block in `evidence/config.yaml` controls independent `sft_train_fraction` / `grpo_train_fraction` and `sft_sampling_seed` / `grpo_sampling_seed`. Default YAML fractions are 0.5 for a pilot; direct converters default to all eligible rows unless `--train-fraction` is supplied. First split by Scene, then validate eligibility, then sample training rows independently without replacement within each intervention source. A nonempty source retains at least one row, otherwise floor(fraction × eligible rows). Validation/test are complete eligible held-out sets. Independent samples may overlap within the training split; no cross-split sharing is allowed. Summary files record the actual source counts, seed, fraction and selected-ID digest. `stage1-data` and `stage2-data` only prepare data, never launch models or training. Explicit recovery augmentation remains optional and is not used by these default commands.

### Shared preparation contract

SFT and GRPO use one stable training-only sampling kernel, with separate method policies and seeds. Lifecycle SFT protects initial/completion states when enabled; GRPO still samples only reviewed goal-preserving and goal-disrupting decisions independently and retains all eligible evaluation rows. The same decision/case/scene identity binds private reference labels; GRPO completion targets must match the replayed answer and completion readiness. GRPO quality now reports action and source coverage per split. Both data builders reject outputs inside or above the frozen Unified source. Prepared GRPO reuse requires the same recipe and matching checksums for all published data and sidecars; older preparations without checksums need a fresh output or explicit rebuild. This is CPU preparation, not a training run.

The default dataset and experiment paths now refer to `final_500_10000`. Use explicit paths for earlier pilots. The redundant root CLI aliases `train_maestro.train_grpo` and `train_maestro.backfill_reward_states` are retired; use `train_maestro.policy.train` and `train_maestro.data.backfill_rewards` respectively. The preferred `verl-stage2` and independent dataset preparation entrypoints are unchanged.

### Current data source contract

All consumers use `canonical`, `goal_preserving`, and `goal_disrupting`. GRPO rows use `extra_info.source` and explicit `maestro_goal_preserving` / `maestro_goal_disrupting` reward routes. The prepared summary declares the actual `decision_sources` list. Lifecycle states use `goal_preserving_decision` and `goal_disrupting_decision`; completion and initial planning remain independent state types. Regenerate the Unified and prepared datasets in fresh directories after this change. No historical source aliases are supported. Changing source names and decision identities changes deterministic sampling hashes, not the sampling policy or budgets.
