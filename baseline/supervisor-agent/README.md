# SupervisorAgent (training-free, feedback-level O1 adaptation)

Paper: Lin et al., [Stop Wasting Your Tokens: Towards Efficient Runtime Multi-Agent Systems](https://arxiv.org/abs/2510.26585), ICLR 2026.
Original code: https://github.com/LINs-lab/SupervisorAgent.

Independent adaptation of the runtime filter, context aggregation and graded intervention (Sec. 4, Appendix A.3), not an official reproduction or worker-step callback.

- Main and Supervisor LLMs receive only delivered reports, trace summaries, dispatch context and coarse trigger reasons. The CPU filter alone derives non-semantic counts from completed worker traces (steps, exact repeated actions, invalid actions, structured tool failures). Raw step arguments, observations and internal reasoning never enter either LLM prompt through this filter. The numeric counts are stored in audit records.
- Error signals take priority: incomplete/explicit error or at least min(3, loop_window) consecutive structured failures. Inefficiency: at least loop_window repetitions of the exact tool and parameters, at least min(3, loop_window) invalid actions, repeated Main task/result batches, or crossing a cumulative ordinary-worker step interval. Long feedback is checked next. Repetition and failure signals are not proof of factual error.
- GAIA defaults remain 8 (aggregate completed ordinary-worker steps, not Main rounds), 5 (loop window), 3000 characters. A parallel batch triggers at most once even across multiple periods. Verification returns do not contribute to recursive filter triggers or the ordinary-worker step clock. Missing traces use reported step counts when available, without inventing failures.
- No trigger: no Supervisor LLM call. Trigger: one structured decision by the same metered Main LLM (up to two format retries). Exhausted malformed decisions produce an explicit diagnostic and no intervention; this is not confirmation of the original report. Transport exceptions are not disguised as successful supervision.
- approve: pass through; provide_guidance: advisory note for the next Main decision; correct_observation: select exact numbered trace-summary lines only, retaining Result and Summary verbatim and protecting lines containing numerical values, source references and explicit limitations/failures. This conservative extraction may still lose unrecognized facts; approve when safe shortening is unavailable.
- run_verification: request one narrow independent check with ordinary worker tools and empty inherited context; do not inherit the previous tool restriction. Fresh reports are linked to their targets, not treated as oracle verdicts. Verification consumes an ordinary O1 round, capped at three and disallowed on the final attempt. Main proposal override behavior is unchanged.
- No changes to shared Runner, Sub-Agent policy, tool budgets, model configuration, evidence ledger or finish gate. This feedback-level method cannot stop an already executing worker loop and is not equivalent to the paper's real-time per-step callback.

Run from repository root:

    python baseline/supervisor-agent/bench_supervisor_omnigaia.py \
      --config baseline/supervisor-agent/config/omnigaia/final/supervisor_omnigaia_qwen3_8b_qwen37_flash.yaml \
      --max-tasks 3 --max-concurrency 1

Remove the smoke-test flags for the frozen final split. Archive old logs before rerunning. MM-BrowseComp uses the same entrypoint and its own final YAML.

    PYTHONPATH=baseline/supervisor-agent:baseline python -m unittest discover -s baseline/supervisor-agent -p 'test_*.py' -v

Trace decision_record includes filter_execution_stats (pre-decision audit only), execution_stats_after_action (including the just-completed delegation), trigger, intervention, diagnostics, proposed Main action, visible history and verification links/round count. Compare accuracy, latency, total calls/tokens, trigger rate and intervention counts. The filter has additional execution-derived signals compared with a strictly text-only adaptation; disclose this in experimental comparisons. Live evaluation is needed to establish benefit.
