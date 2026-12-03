# Environment validation

- `python -m environment.maintenance.audit_supervision --input-dir PATH`: verify frozen supervision hashes, replay public claim history and recompute Thinking without LLM calls.
- `python -m environment.maintenance.validate_batch --batch-dir PATH --questions N --target N`: validate production target attainment, reviewed decisions and private-state integrity.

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
