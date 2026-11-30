# Environment validation

- `python -m environment.maintenance.audit_supervision --input-dir PATH`: verify frozen supervision hashes, replay public claim history and recompute Thinking without LLM calls.
- `python -m environment.maintenance.validate_batch --batch-dir PATH --questions N --target N`: validate production target attainment, reviewed decisions and private-state integrity.

These are read-only quality checks, not additional generation stages. Only the current data contract is supported. Use a fresh directory for a new generation run.
