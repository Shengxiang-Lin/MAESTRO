# Reliability baselines for online Orchestra-o1

The three inference-only, paper-inspired online adaptations each have an
independent Main class, runner entrypoint and final configurations. All reuse
the original O1 execution shell, task budgets, tools and evaluation.

| Method | Focus | Entrypoint |
| --- | --- | --- |
| Omni-Decision | Persistent evidence-state planning and finish gate | baseline/omni-decision/bench_omni_decision_omnigaia.py |
| GBG | Atomic claim-level message governance | baseline/gbg/bench_gbg_omnigaia.py |
| SupervisorAgent | Adaptive runtime supervision | baseline/supervisor-agent/bench_supervisor_omnigaia.py |

See each method's README for its paper, adaptation differences, smoke-test
commands and final configs for OmniGAIA and MM-BrowseComp. For example:

    python baseline/omni-decision/bench_omni_decision_omnigaia.py \
      --config baseline/omni-decision/config/omnigaia/final/omni_decision_omnigaia_qwen3_8b_qwen37_flash.yaml \
      --max-tasks 3 --max-concurrency 1

The shared reliability_core.py exposes only public_reports(), the common
Main-visible feedback extraction contract. All extra LLM calls are metered;
verification actions use the original O1 round budget. Do not expose private
oracle labels. Report task success, recovery, unnecessary verifications,
total tokens, cost and latency.

CPU tests:

    python -m unittest discover -s baseline -p 'test_reliability_baselines.py' -v
    python -m unittest discover -s baseline/omni-decision -p 'test_*.py' -v
    python -m unittest discover -s baseline/gbg -p 'test_*.py' -v
    python -m unittest discover -s baseline/supervisor-agent -p 'test_*.py' -v
