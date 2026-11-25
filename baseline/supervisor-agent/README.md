# SupervisorAgent (training-free, O1-adapted)

Paper: Lin et al., [Stop Wasting Your Tokens: Towards Efficient Runtime Multi-Agent Systems](https://arxiv.org/abs/2510.26585), ICLR 2026.
Original code: https://github.com/LINs-lab/SupervisorAgent.

Independent adaptation of the paper's runtime filter, context aggregation and graded intervention (Sec. 4, Appendix A.3), not an official reproduction.

- Observe only delivered Main-visible Sub-Agent reports, trace summaries and actual dispatch instructions/context. No hidden worker trace, simulator labels or answer.
- CPU filter prioritizes incomplete/explicit error, repeated task+result and periodic strategy checks, then long observations. GAIA defaults: 8 rounds, 5-round loop window, 3000 characters; periods are O1 rounds rather than internal worker steps. O1 already summarizes worker completions, so ordinary short successful reports do not automatically trigger the paper's special completion purification hook.
- No trigger: no Supervisor LLM call. Trigger: one structured decision by the same metered Main LLM (up to two format retries), using recent task-local history and intervention context.
- approve: pass through; provide_guidance: add advisory note; correct_observation: replace observation text with verbatim selected spans while retaining task and status; prompt explicitly requires preservation of result values, evidence and caveats. Original logs are untouched. This conservative extractive adaptation cannot invent factual corrections and can still lose relevant details.
- run_verification: actual O1 worker delegation with original available tools, neutral task and empty inherited context, then expose the fresh report linked to its target. Verification consumes an ordinary O1 round, capped at three and disallowed on the final attempt. Verification is not guaranteed truth. A verification report is not recursively supervised. The standard Main planner is still called on intervention rounds; its proposal is overridden when verification is selected, and all calls are metered.
- No evidence ledger, lineage graph, confidence estimator, extra model weights, or finish gate. The original Main action schema and task budgets remain unchanged.

Run from repository root:

    python baseline/supervisor-agent/bench_supervisor_omnigaia.py \
      --config baseline/supervisor-agent/config/omnigaia/final/supervisor_omnigaia_qwen3_8b_qwen37_flash.yaml \
      --max-tasks 3 --max-concurrency 1

Remove the smoke-test flags for the frozen final split. MM-BrowseComp uses the same entrypoint and its own final YAML.

    python -m unittest discover -s baseline/supervisor-agent -p 'test_*.py' -v

Trace decision_record includes trigger, intervention, proposed Main action, visible history and verification links/round count. Compare success, latency, tokens, costs, trigger rate and intervention counts. The filter cannot reliably detect plausible but silently wrong reports; this is a limitation of rule-triggered supervision, not a hidden semantic critic.
