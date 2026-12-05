# Environment validation

- `python -m environment.maintenance.audit_supervision --input-dir PATH`: verify frozen supervision hashes, replay public claim history and recompute Thinking without LLM calls.
- `python -m environment.maintenance.validate_batch --batch-dir PATH --questions N --disrupting-target N --preserving-target N`: validate production target attainment, reviewed decisions and private-state integrity.

These are read-only quality checks, not additional generation stages. Only the current data contract is supported. Use a fresh directory for a new generation run.

The batch gate also requires the current Dataset/Case/Pair contract and all
private evidence, decision supervision and Thinking manifest sections. Missing
or obsolete production layouts are not accepted as completed batches.

### Cross-goal contrast audit

Read the two accepted private catalogs without modifying either bank:

```bash
python -m environment.maintenance.audit_goal_contrast --batch-dir "$ROOT"
```

This optional diagnostic never guides generation, admission, or training.


### Execution coverage audit

```bash
python -m environment.maintenance.audit_tool_coverage --input-dir "$ROOT/unified"
```

Optional `--sft-dir` and `--length-report` audit sampled and actually retained
SFT rows. The latter verifies the ordered retained-ID digest. Counts come
only from delegate_action task tool lists, never from prompt availability.

### Console and machine-readable reports

Production batch logs use short phase summaries. Unified retains its complete
`manifest.json` and `quality_report.json`; batch acceptance retains
`acceptance.json` even if the gate fails. Warnings and acceptance errors are
shown explicitly, but verbose explanatory metadata and hashes stay in JSON.
Existing audit commands without an output flag still emit JSON to stdout
(for example, existing `tee` scripts continue to work).

For concise interactive audit output, save the full report explicitly:

```bash
python -m environment.maintenance.audit_lifecycle --input-dir "$ROOT/unified" --output "$ROOT/lifecycle_audit.json"
python -m environment.maintenance.audit_tool_coverage --input-dir "$ROOT/unified" --output "$ROOT/tool_coverage.json"
python -m environment.maintenance.audit_input_contract --output "$ROOT/input_contract.json"
```

For standalone Unified export, use `--summary` to avoid dumping the complete manifest.

### Remaining diagnostic interfaces

The same optional `--output FILE` contract applies to:

- `audit_supervision --input-dir PATH`: frozen hashes, public claims and Thinking replay.
- `audit_goal_contrast --batch-dir PATH`: independently accepted witness catalogs.
- `audit_recovery --batch-dir PATH`: bounded post-decision recovery; optional model review with `--review-config`.

All seven maintenance report commands share the same output option. Without
it, stdout remains JSON. The recovery diagnostic never publishes continuation
training rows. Maintenance must not alter source journals or bypass frozen
source fingerprints. Historical completion remains a dependency of recovery
diagnostics and pre-typed fixtures, not a supported historical generation CLI.

`audit_lifecycle` reports `published`, `supervision_ready`, and optional
`selected_sft_splits`. The pre-selection readiness predicate is shared with
Batch Acceptance; neither report claims final training admission.

Production review settings explicitly select Author/Critic Thinking and output
budgets in the four YAML files. Preflight sends a real JSON completion for each
unique endpoint/model/Thinking/budget/timeout policy after checking the inventory.
The probe consumes a small model request; it does not publish training data.
Question review aborts on three consecutive backend-only rejected questions;
semantic Guard/Critic rejections are not a system-failure trigger. A fresh batch
root is required after changing review generation settings.
