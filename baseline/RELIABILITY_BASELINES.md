# Reliability baselines for online Orchestra-o1

Independent implementations under baseline/:
- a-trust: attention-based message trust (small trained classifiers)
- omni-decision: training-free persistent Evidence Ledger planner
- propuq-mas: propagation-aware UQ
- hassum: semantic entropy/density uncertainty routing
- verifymas: online-prefix error-hypothesis verifier

These are paper-inspired online adaptations, not full reproductions.

Omni-Decision uses its own Main class, with the original O1 tools, runner,
action schema and evaluation. Use its dedicated entrypoint and final configs:

    python baseline/omni-decision/bench_omni_decision_omnigaia.py \
      --config baseline/omni-decision/config/omnigaia/final/omni_decision_omnigaia_qwen3_8b_qwen37_flash.yaml \
      --max-tasks 3 --max-concurrency 1

The old advisory risk-score implementation has been removed. The legacy
`reliability_benchmark.py --method omni-decision` entrypoint forwards to
the dedicated planner when given an Omni-Decision config explicitly.
See baseline/omni-decision/README.md for tests, output and limitations.

The other four methods retain the advisory review interface:

    python baseline/reliability_benchmark.py --method propuq-mas \
      --config baseline/orchestra-o1/config/omnigaia/pretest/orchestra_o1_omnigaia.yaml \
      --max-tasks 3 --max-concurrency 1

    python -m unittest discover -s baseline -p 'test_reliability_baselines.py'

Method options are a JSON object. A-Trust requires actual white-box weights
and trained classifiers. HASSUM uses text-only resampling unless actual worker
samples are supplied. VerifyMAS is originally offline attribution, not an
online planner. All extra LLM calls are metered. Review inputs are only
Main-delivered feedback; do not expose private oracle labels. Report task
success, recovery, unnecessary verifications, total tokens, cost and latency.
