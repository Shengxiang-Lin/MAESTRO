# Genealogy Governance (O1-adapted, training-free)

Paper: [From Spark to Fire: Modeling and Mitigating Error Cascades in LLM-Based Multi-Agent Collaboration](https://arxiv.org/abs/2603.04474), Sections VI–VII, v2.

This independent adaptation preserves the message-layer intervention, not the
Omni-Decision task-needs ledger. No parameter training, oracle labels, external
answer keys, or private task graphs. It differs from the paper's DeBERTa NLI
and curated knowledge base: the configured Main LLM performs NLI-style
judgments and fresh O1 workers access the original available tools. A worker
observation is a fallible verification anchor, not certified ground truth.

## Runtime

1. Atomize newly delivered worker feedback into quoted factuality/faithfulness
   claims. Keep original reports only for audit, not the Main prompt.
2. Maintain a persistent lineage graph with source report IDs, entailment,
   contradiction and explicit premise dependencies. A claim begins yellow;
   only verified observations or support from confirmed lineage can turn green.
   Contradiction against confirmed lineage turns red.
3. Route red atoms for correction and selected yellow atoms for fresh worker
   verification. Main's proposed action is replaced with an ordinary O1
   delegate_task batch on that round. Verification requests use a neutral
   question, empty prior context, original worker model and tools where
   available; independence is approximate, not guaranteed.
4. Fresh report adjudication can confirm, refute or remain unresolved. Red
   atoms and descendants of rejected premises are excluded from Main's history;
   corrected observations can be released. Unresolved atoms retain explicit
   unverified tags. No special completion gate or question-derived needs DAG.
5. Bound verification by the same O1 max_attempts, per-atom retries, and
   verification rounds; reserve a last decision for normal planning. Original
   raw trajectory, cost, proposals, interventions, and graph snapshots remain
   auditable. Format failures use the O1 parser with at most two retries and
   never silently accept raw unfiltered feedback.

## Configuration

Final YAMLs inherit O1's model roles, tools, frozen 100-task splits, max_attempts,
and concurrency, with independent result/trajectory paths. The genealogy block
sets these O1-specific adaptation controls (not paper-calibrated hyperparameters):

    genealogy:
      governance_policy: balanced
      max_verification_rounds: 3
      max_verifications_per_round: 2
      max_atom_retries: 2

speed: skip verification of yellow atoms; still correct red atoms.
balanced: prioritize red and conflicting or materially important yellow atoms.
strict: route all yellow atoms subject to budget. The paper's balanced policy
uses sender hubs; O1 workers are normally one-shot and Main is the hub, so this
adaptation selects task-material or conflicting atoms instead. Verification
does not extend the task's attempt budget; additional tool calls count in costs.

## Run from repository root

    python baseline/genealogy-governance/bench_genealogy_omnigaia.py \
      --config baseline/genealogy-governance/config/omnigaia/final/genealogy_omnigaia_qwen3_8b_qwen37_flash.yaml \
      --max-tasks 3 --max-concurrency 1

MM-BrowseComp uses the same entrypoint with its final config.
To test the deterministic reducer, no model weights or APIs are needed:

    python -m unittest discover -s baseline/genealogy-governance -p 'test_*.py' -v

Report the method as Genealogy Governance (O1-adapted), not an exact reproduction.
Compare clean/untrusted accuracy, intervention count, quarantined atoms,
recovery, total calls, token/cost and latency. Live model evaluation is required
to establish efficacy; the rule layer cannot guarantee true facts or eliminate
hallucinations by the downstream Main Agent.
