# Trusted stage — Sub-Agent report substep

This is the **first internal step** of `python -m environment generate-trusted`.
Its settings are in `environment/configs/trusted.yaml`, not a separate
`subagent_reports.yaml`.

The code deterministically realizes each accepted Stage-1 Macro Task under
`trusted/subagent/oracle/`, then runs the independent Author/Critic to
naturalize `answer`, `summary` and `trace_summary`. The exact typed
WorkProduct, supporting FactRefs and source-scope execution are immutable.
Only complete Scenes whose reports pass the strict Guard and Critic are
published to `trusted/subagent/subtasks.jsonl`.

The private per-Macro journal is resumable. A failed or fallback report is
never treated as LLM-reviewed-positive feedback for the trusted Main
substep. The internal Python function `generate_subagent_reports` remains
available for unit tests and diagnostics; it is not a second production CLI.
