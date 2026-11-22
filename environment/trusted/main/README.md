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
