# Trusted stage — Main orchestration substep

This is the **second internal step** of `python -m environment generate-trusted`,
using the same `trusted.yaml` as the Sub-Agent report substep. There is no
standalone `main_orchestration.yaml` or second generation command.

The compiler freezes Macro DAG dependencies, legal parallel batches,
task/model/tool routing, source scopes and output fields. The Author produces
only Main-visible task prose and reasoning; an independent Critic plus strict
Guards reject hidden evidence, invented actions/identifiers and invalid
completion claims. A rejected Delegate or Completion revision rejects the
whole Scene; a template is never a reviewed positive fallback.

`trusted/main/` publishes `episodes.jsonl`, `main_turns.jsonl`,
`accepted_scenes.jsonl`, private teacher alignment and rejection audits.
A `clean_reference_id` is computed from the frozen World/DAG and reviewed
Sub-Agent Finish Results; styling does not change it. The untrusted Stage
consumes the accepted-scene bank and exact clean Episodes, then independently
checks the trusted history before injecting a latest-batch fault.

The Main builder remains a testable internal Python function, but is not
an independently configured production stage.

## Contract-preserving Main prose recovery (v3)

For versioned scenes, the final allowed Author attempt after unsuccessful
naturalization uses the complete compiled local instruction and the original
public handoff. A fresh reasoning-only draft and independent Critic review of
both reasoning and compiled assignment are mandatory. The action retains the
native reviewed mode for compatibility; private authoring metadata and summary
separately record `compiled_reviewed_recovery`. No extra Author revision budget,
no automatic pass and no replacement of a rejected complete episode by a template.
Reasoning may explain conditional later work while the current task instruction
stays within its output/source/key/condition contract. Multi-parent literal
identifier witnesses are shared with the existing reasoning fidelity guard.

Re-evaluate Main only on previous failures and deterministic accepted controls:

    python -m environment.trusted.main.pilot_retry --batch-dir PATH --output-dir PATH/main_retest --controls 10

This writes a separate selected scene bank and Main output, reuses the original
reviewed reports, and leaves previous journals/publication unchanged. Do not
combine old and new reference banks without replay validation.

### Publish combined Pilot references

    python -m environment.trusted.main.combine_references --batch-dir PATH --retry-dir PATH/main_retest --output-dir PATH/main_combined

Prefer reviewed retest episodes for the same Scene; preserve accepted original
references for untouched Scenes. Validate original/retest input hashes,
renderer configuration, public turns, private alignment, tool assignment and
independent trusted replay before writing a fresh publication-only bank.
Use explicit Untrusted and Unified Export input paths for this bank; it is
not a resumable generation journal. No LLM calls or original file edits.
