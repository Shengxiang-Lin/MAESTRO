# Trusted stage — Sub-Agent report substep

This is the **first internal step** of `python -m environment synthesize-trajectories`.
Its settings are in `environment/configs/trajectory_synthesis.yaml`, not a separate
`subagent_reports.yaml`.

The code deterministically realizes each accepted Question Macro Task under
`canonical/subagent/oracle/`, then runs the independent Author/Critic to
naturalize `answer`, `summary` and `trace_summary`. The exact typed
WorkProduct, supporting FactRefs and source-scope execution are immutable.
Only complete Scenes whose reports pass the strict Guard and Critic are
published to `canonical/subagent/subtasks.jsonl`.

The private per-Macro journal is resumable. A failed or fallback report is
never treated as LLM-reviewed-positive feedback for the trusted Main
substep. The internal Python function `generate_subagent_reports` remains
available for unit tests and diagnostics; it is not a second production CLI.

The per-Macro `private/diagnostics/review_audit.jsonl` is opt-in through
`generation.diagnostics: true` or `synthesize-trajectories --diagnostics`.
The accepted/rejected journal, complete Scene publication, rejection file,
and aggregate summary remain mandatory; disabling diagnostics does not skip review.

## Public handoff contract

After the natural-language answer, Summary and Trace have passed Guard and Critic, every intermediate task publishes its exact complete locally delivered relation with the existing `values` / `source_fact_refs` representation in `finish_result.result`. This is the same format previously reserved for certain cited tasks. It does not depend on the anomaly label or presence of Context. Summary and public Trace remain natural language; concise terminal answers retain their existing policy. The private trace, unused source rows and future answers are never inserted into the public result. Canonical replay checks the new cited delivery against its frozen handoff, and the opportunity audit reads only the public trace narrative. Old Canonical banks are not silently rewritten. Rebuild Canonical in a fresh directory from the same accepted tasks before measuring new capacity; historical parsers can still replay old banks. No change to task planning, fault families, goal labels or sampling proportions.

Cited handoffs use a code-owned exact Result (the same relation reviewed and published). The Author writes only Summary and Trace Summary; the independent Critic checks those narratives against the delivered relation and task-local evidence. Concise terminal natural answers retain their existing three-field review path. Extra model-authored answer fields are ignored for cited handoffs; missing or inaccurate narrative is still rejected. No reviewed fallback is published.

The narrative prompt shares the original detailed task-local instructions across cited and natural-answer reports. Both Summary and Trace Summary remain mandatory. A list of nonempty textual trace bullets is joined losslessly before the same Guard and Critic; missing or malformed traces are rejected. Private guard diagnostics record raw response keys, trace presence/type and a bounded preview. No missing narrative is fabricated or counted as reviewed.

## Report package

The canonical report implementation is organized by responsibility:

- `report/author.py`: report generation and independent review orchestration.
- `report/prompts.py`: Author/Critic instructions.
- `report/contract.py`: frozen teacher contract and source-scoped operations.
- `report/rendering.py`: exact result and trace presentation.
- `report/validation.py`: deterministic report checks.
- `report/scope.py`: Macro-local claim boundary.
- `report/grounding.py`: evidence and citation verification.
- `report/surface.py`: reviewed public report projection.

Import from the owning module. The previous flat report modules are retired;
serialized schemas and public report content remain unchanged. New generation
uses the updated source-signature paths.
