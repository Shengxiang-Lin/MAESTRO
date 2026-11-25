# Reliability baselines for online Orchestra-o1

Independent implementations under baseline/:
- a-trust: attention-based message trust (small trained classifiers)
- omni-decision: training-free persistent Evidence Ledger planner
- supervisor-agent: adaptive runtime supervision (training-free)
- gbg: training-free atomic claim-level message governance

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

GBG uses its own message governance Main class. See baseline/gbg/README.md for its dedicated runner and final configs.

SupervisorAgent uses its own Main class and final configurations. See baseline/supervisor-agent/README.md.

A-Trust retains the advisory review interface:

    python baseline/reliability_benchmark.py --method a-trust \
      --config baseline/orchestra-o1/config/omnigaia/pretest/orchestra_o1_omnigaia.yaml \
      --max-tasks 3 --max-concurrency 1 \
      --options '{"attention_model":"/models/Qwen3-8B","classifier_dir":"/path/a_trust_head"}'

    python -m unittest discover -s baseline -p 'test_reliability_baselines.py'

Method options are a JSON object. A-Trust requires actual white-box weights
and trained classifiers. All extra LLM calls are metered. Review inputs are only
Main-delivered feedback; do not expose private oracle labels. Report task
success, recovery, unnecessary verifications, total tokens, cost and latency.
