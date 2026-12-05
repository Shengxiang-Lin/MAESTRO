# Unified orchestration dataset

Unified Export consumes the exact Question Scene bank, reviewed Trusted
Sub-Agent reports and Main episodes, and both goal-conditioned intervention publications.
It is not a generation stage. Only the current three-source schema is supported.
Both intervention banks are mandatory, independently verified and nonempty.
Generation settings, decision construction, reward snapshot reads and Thinking
publication use explicit `canonical`, `goal_preserving` and `goal_disrupting`
phase names. Intervention manifest settings must match the requested partition.
The same three names are used for serialized decision sources, supervision,
and downstream training. `trust_label` remains a separate evidence property.
The explicit CLI requires `--goal-preserving-path` and `--goal-disrupting-dir`.
Production acceptance requires both positive decision targets. The offline
orchestration smoke generates both banks separately with template language;
this is a contract test, not a real-model acceptance result. CI additionally
runs the training round-trip smoke against an isolated copy of this exact
Unified dataset, without bypassing production integrity audit.

```bash
ROOT=environment/data/batches/final_500_10000
python -m environment.data_export --batch-dir "$ROOT" --summary
python -m environment.data_export.audit --output-dir "$ROOT/unified" --require-production --output "$ROOT/dataset_audit.json"
python -m environment.maintenance.validate_batch --batch-dir "$ROOT" --questions 500 --disrupting-target 5000 --preserving-target 5000 --output "$ROOT/acceptance.json"
```

## Canonical output

```text
unified/
  manifest.json
  quality_report.json
  cases.jsonl
  decisions.jsonl
  decision_supervision_report.json
  views/
    decision_pairs.jsonl
    orchestration_supervision.jsonl
    thinking.jsonl
  private/
    scenes.jsonl
    decision_labels.jsonl
    claim_state_supervision.jsonl
    trusted_evidence.jsonl
    untrusted_evidence.jsonl
```

The dataset schema is `maestro.orchestration_dataset`. Cases use the same `source`
values as decisions (`canonical`, `goal_preserving`, `goal_disrupting`). Both
intervention sources share one `intervention` payload with `decision_round`;
publication status is recorded only in `recovery`. Cases link a faulty
history to its clean reference using `clean_case_id`; the clean Case owns
the episode once. Both intervention sources contribute only published Cases;
rejected or unpublished candidate journals stay in their original banks.
Unified verifies a one-to-one mapping between intervention Cases and reviewed
decisions, and checks the published episode against its source journal.
Every decision records the exact native O1 prompt and
reference Action. Its `trust_label` is `trusted` or `untrusted`; `source` is
`canonical`, `goal_preserving` or `goal_disrupting`. Unified decisions do not duplicate source
metadata in `stage` or `sample_type`; `decision_sources` is the single source
count in the manifest. Decision IDs retain their serialized
production-phase prefixes (`canonical:`, `goal_preserving:`, `goal_disrupting:`).
Canonical Case IDs use `canonical:` as well. Raw intervention slots and their
cross-bank qualification are unchanged. The shared
`identity.py` module owns generation, qualification and training sample parsing;
only bank-local replay and identity validation may project a qualified
identity to its raw slot, never cross-bank reward or evidence joins. Pair fields are
`canonical_case_id`, `canonical_decision_id`, `intervention_case_id` and
`intervention_decision_id`. Pairs link the same Scene, decision round and
clean reference; they are counterfactual contexts, not preference pairs.

Untrusted publication is a single independently reviewed next decision
after the latest faulty feedback, not an entire recovery trajectory.
`recovery.decision_accepted` must be true for every published intervention Case.
Global recovery is not recorded because future execution is not observed.
Only a reviewed positive is eligible for production training.

## Evidence and Thinking

Private evaluator files contain the frozen Scene, typed WorkProducts,
claim snapshots and reward states. They must never enter the policy prompt.
`supervision/task_progress.py` owns teacher-only progress, while
`data_export/supervision_view.py` owns the frozen Unified supervision projection.
The compact supervision view provides eligibility and evidence/decision
metadata, not duplicate prompts or Actions. Canonical and both intervention banks
construct Thinking after their reviewed Actions. Unified Export requires
all participating Thinking publications and verifies prompt/action identity. Thinking
uses public evidence reasoning, task progress and orchestration plan;
requires_review rows are not valid positive Thinking targets.

Output hashes and publication counts are recorded in the manifest. The
`quality_report.json` audit independently recomputes `reward_state_coverage`
from each actual private label (missing, invalid, unscorable, and valid by
source). Production requires exact coverage, captured decision context and
valid proof binding; the manifest does not repeat reward coverage counts.
Source fingerprints
record both intervention banks symmetrically (manifest, episodes, turns,
round index, private reward states and claim snapshots), alongside canonical
sources including the generation manifest. Export checks all declared generation
source-code hashes against the current implementation, and binds the exact
canonical report input. It checks the 18 input file hashes again before final
publication. Both banks also bind all indexed final journal slots by a single
aggregate SHA-256 digest per bank, counting present and missing slots; no
per-file digest list is persisted. Export and batch acceptance recheck final
journals and the original Thinking manifests and files. Production audit
recomputes the quality report from frozen labels and checks the 13 required
output files; obsolete files under `views/` or `private/` are rejected.
Publication itself requires the exact output inventory. Readers allow
additional top-level user-generated reports. Training only needs the frozen Unified dataset. The accepted-case counts
are `accepted_goal_preserving_cases` and `accepted_goal_disrupting_cases`.
Both banks also record journal outcome counts without copying diagnostic Cases.
The audit
validates the current contract, pairing, private context and supervision.
Run `python -m environment.data_export.supervision_view --output-dir "$ROOT/unified"`
for read-only scheduling and reasoning-surface diagnostics (no new output file
unless explicitly requested). Run
`python -m environment.maintenance.audit_supervision --input-dir "$ROOT/unified"`
for a read-only replay of the frozen public evidence and Thinking.

## Training conversion

The unified dataset is unsplit and method-agnostic. Downstream training
owns selection, Scene-level splits, formatting and rewards. Clean and
faulty decisions from the same Scene must not cross splits. Native Action
format is unchanged; no fallback may be silently promoted to an LLM-reviewed
positive. Use fresh output directories after code or schema changes.

Canonical decisions remain in Unified as replay/reference artifacts and may be included in SFT with the explicit lifecycle option. GRPO independently selects reviewed goal-preserving and goal-disrupting decisions. Split by Scene before training-only sampling; do not subsample this immutable publication itself. The model-free training entrypoint `bash train_maestro/run/pipeline.sh prepare-data` exports both datasets using the same frozen Scene split, with separate training sample pools. Configure the Unified path and a fresh experiment root before running it.
