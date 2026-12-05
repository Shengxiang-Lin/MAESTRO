# Trusted stage — Main orchestration substep

This is the **second internal step** of `python -m environment synthesize-trajectories`,
using the same `trajectory_synthesis.yaml` as the Sub-Agent report substep. There is no
standalone `main_orchestration.yaml` or second generation command.

The compiler freezes Macro DAG dependencies, legal parallel batches,
task/model/tool routing, source scopes and output fields. The Author produces
only Main-visible task prose and reasoning; an independent Critic plus strict
Guards reject hidden evidence, invented actions/identifiers and invalid
completion claims. A rejected Delegate or Completion revision rejects the
whole Scene; a template is never a reviewed positive fallback.

`canonical/main/` publishes `episodes.jsonl`, `main_turns.jsonl`,
`accepted_scenes.jsonl`, private teacher alignment and rejection audits.
A `clean_reference_id` is computed from the frozen World/DAG and reviewed
Sub-Agent Finish Results; styling does not change it. The untrusted Stage
consumes the accepted-scene bank and exact clean Episodes, then independently
checks the trusted history before injecting a latest-batch fault.

The Main builder remains a testable internal Python function, but is not
an independently configured production stage. It requires the current execution
tool contract at admission; missing or retired versions are rejected before
report replay. Teacher-only task progress is always supplied for delegation
and completion, never added to the policy prompt. Canonical episodes use the
current `maestro.canonical_episode.v1` format plus the shared evidence-semantics
version. The generation manifest records the same format and semantics;
fixed dispatch and public completion policies are no longer serialized switches.

## Contract-preserving Main prose recovery

The final allowed Author attempt after unsuccessful
naturalization uses the complete compiled local instruction and the original
public handoff. A fresh reasoning-only draft and independent Critic review of
both reasoning and compiled assignment are mandatory. The action retains the
native reviewed mode; private authoring metadata and summary
separately record `compiled_reviewed_recovery`. No extra Author revision budget,
no automatic pass and no replacement of a rejected complete episode by a template.
Reasoning may explain conditional later work while the current task instruction
stays within its output/source/key/condition contract. Multi-parent literal
identifier witnesses are shared with the existing reasoning fidelity guard.

### Main generation request projection

The exact O1 history and the evidence obligations of its internal reasoning
contract remain unchanged. Round evidence contracts carry only public evidence
and private validation limits; no historical stage/version tag is required. Trusted local-contract Author/Critic requests omit exact duplicate
history rows and duplicate contract aliases. The Critic receives one current
slot contract plus authored additions; the code-owned context suffix is
available in the contract and is not transmitted again in candidate context.
Contextual source record schemas remain in public history rather than clipped
handoff summaries. Server context-window rejection is recorded explicitly and
stops repeated identical prose revisions; compiled recovery may still make a
distinct, smaller request. Request-size diagnostics report characters, not
tokenizer estimates. Invalid global-goal objections trigger independent
local-scope re-review, never automatic acceptance.

## Action package

The Main action implementation is organized under `action/`:

- `delegation.py`: `author_canonical_delegation()` owns task prose and bounded compiled-prose recovery; `author_evidence_reasoning()` owns reasoning for frozen evidence requests. Both use the same internal review engine.
- `completion.py`: grounded completion prose, public derivation checks and independent review.
- `assignment.py`: frozen task assignments and dependency-safe public context.
- `contract.py`: local task obligations and public identifiers.
- `prompts.py`: Author/Critic instructions.
- `review.py`: independent review verdict checks and scoped review payloads.
- `validation.py`: deterministic action and prose checks.

Import from the owning module. Flat action modules are retired; serialized
contract obligations and generation behavior are unchanged. Local task
contracts and teacher-only task progress are constructed and consumed within
the same production pipeline. They carry their actual obligations and evidence
without redundant version tags. Persisted episode formats, evidence semantics,
tool contracts and source fingerprints retain their admission checks. Clean
reference identity contains only its ID and the three evidence fingerprints;
capability policy records its actual limits rather than a version label. Export
requires current Canonical format and evidence semantics in the manifest.

The review module owns validated repair guidance, structured Critic requests,
and the existing bounded Main request retry policy. The contract module only
compiles task obligations and validates or completes their public prose.
