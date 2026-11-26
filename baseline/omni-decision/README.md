# Omni-Decision (training-free, O1-adapted)

Paper: [Omni-Decision: Evidence-Ledger Planning for Omni-Modal Agents](https://arxiv.org/abs/2607.11433).
Independent inference-only adaptation, not the full State-SFT / Decision-RL model.

## Runtime

- Initialize minimal atomic needs (one independently verifiable value each),
  with explicit external fact and final computation types. Include required
  operands, not redundant procedure or formula slots. Dependencies represent
  actual value dependencies, not a tool execution order.
- The same metered Main LLM reviews newly delivered tool observations jointly;
  only token-budget constraints split the batch. Deterministic source-local
  span references recover exact original text without asking the LLM to copy it.
  A single source_id identifies the parent report; span order and duplicates
  are normalized, and disjoint excerpts are separately provenance-checked.
  Exact quoted text remains accepted only when it matches a visible source.
  Failed observations may explain a partial judgment but cannot establish facts.
  Numeric scalar computation values must themselves appear in cited excerpts;
  the same Critic checks operands, operation and units. This literal check is
  not an independent arithmetic verifier.
- The deterministic reducer maintains U/F/E/C (needs, facts, evidence,
  conflicts). It validates identifiers, orders updates by prerequisites,
  retains pending observations, and rechecks those after prerequisites close.
  A positive resolve judgment for an unconflicted need becomes sufficient;
  incompatible values still open conflicts. An existing Critic can propose
  narrowly scoped repairs to unfilled need definitions, never rewrite a
  committed fact or conflict. Required question fields must not be demoted.
- Main receives compact usable facts/evidence, unresolved needs/conflicts,
  latest open-need judgments and metadata of new reports, not raw histories.
  The Answer Critic separately checks requirement coverage, evidence support
  and computation consistency in one call; PASS requires all three booleans.
  Gate failures use a compact replan prompt: open needs require acquisition;
  a closed ledger permits one revised answer and another check. If replan
  format attempts fail or the revised answer is blocked, an ordinary worker
  delegation targets a runnable gap (or checks the answer if no gap is declared).
  This deterministic repair is explicitly logged and consumes an existing O1
  round, not an extra agent or budget. A final round must finish instead of
  dispatching an unconsumable worker task; unresolved closure is explicitly
  forced, never PASS. A context that cannot fit can still end the task early.
- Local tokenizer/chat-template preflight and bounded JSON retries remain.
  No oracle state, additional model role, risk model, confidence threshold,
  voting or training. Reuse O1 tools, runner, parallelism and evaluation.

The adaptation uses delivered observations rather than intervening within a
running worker. Exact references establish provenance, not truth. A critic can
still misjudge evidence, dependencies or optionality. These changes require
matched benchmark runs to establish performance.

## Run

    python baseline/omni-decision/bench_omni_decision_omnigaia.py \
      --config baseline/omni-decision/config/omnigaia/final/omni_decision_omnigaia_qwen3_8b_qwen37_flash.yaml \
      --max-tasks 3 --max-concurrency 1

Remove smoke-test flags for the frozen Final 100. MM-BrowseComp uses the same
entrypoint and its corresponding final YAML. Use the canonical config names;
historical versioned YAMLs are no longer needed. New logs are isolated under
logs/omnigaia_final/omni_decision/ or logs/mm_browsecomp_final/omni_decision/.
Existing logs are not deleted. Archive previous results in the canonical
directory before rerunning to avoid mixing old and new trajectories.
Compare accuracy, calls, tokens, latency, costs,
open needs and forced answers. Trajectory decision_record.method is omni-decision.

## Tests

    python -m unittest discover -s baseline/omni-decision/test -t baseline/omni-decision -p 'test_*.py' -v

Tests include real parser regression, span references, same-round conflicts,
need revision, pending evidence, compact planner view, token budget and final
action handling. Integration tests require the repository's Python dependencies;
no live model or external tools are needed.
