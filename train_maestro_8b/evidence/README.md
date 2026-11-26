# Stage 1 — Untrusted-centered Counterfactual Evidence Reasoning (CER)

The frozen Unified Dataset is the only input. One published Untrusted decision
is one candidate training row. Every original pair is recorded in
pair_audit.jsonl, including skipped rows. Clean is an offline matched reference,
not a second prediction target or training context.

Export schema maestro.counterfactual_evidence_reasoning.v3:
history and implication belong exclusively to the Untrusted decision.
clean_reference always records the original Clean decision ID and, if grounded,
its implication. ranking_eligible is true only if the clean implication is
incompatible with an explicit observation of the Untrusted history.
The exporter reports original_clean_pairs, untrusted_prediction_targets,
clean_references, ranking_pairs and reference_basis/ranking_basis counts.
Direct relation checks, reported support claims, and changed delivered projections
are audited separately; a projection mismatch is not verification of the
underlying filter, lookup or calculation. A reported process is not ground truth.
Parser failure alone never implies agreement. Ambiguous cases remain
prediction-only or are skipped with a reason.

The original frozen LM head scores only target tokens. Prediction is
the negative mean token log likelihood of the supported Untrusted implication.
For an eligible clean reference, a softplus ranking term prefers that supported
answer over the swapped clean implication under the SAME Untrusted prefix.
Each row also carries the reviewed original Untrusted O1 prompt and reference_action verbatim. A separate action completion (original JSON + EOS, default O1 chat template) contributes action NLL. The full loss is prediction + cf_weight * ranking + action_weight * action_nll, with defaults 0.3 and 1.0. Two or three candidate forwards per row; no Clean history goes through the trainer. Unreviewed action references are rejected. EVIDENCE_ACTION_WEIGHT=0 and EVIDENCE_CF_WEIGHT=0 are independent ablations.
Only LoRA transfers to Stage2. Scenario is retained solely for audit/evaluation.

Run evidence-export, review summary.json and train-only examples.json, then
smoke-test evidence-train in a fresh checkpoint directory. Re-export older data into v3; there is no legacy dataset loader. No Environment
regeneration or LLM calls are required. clean_val.jsonl and clean_test.jsonl
contain separate grounded held-out reference examples for future evaluation;
the trainer does not consume these files. Validation reports Untrusted NLL,
action NLL, CF loss, one-way pair accuracy and margin, not free-generation exact match or task success.

Natural delivery parsing accepts complete counted/bulleted candidate sets, explicit entity-bound observation lists, and whole short entity labels. A verbatim opaque Result reference is separately audited as literal_delivery; it is never sufficient for ranking. Explicit identical ratio assignments can support a direct comparison independently of report formatting. No upstream key or missing filter value is filled from task instructions alone.

Stage2 accepts the v3 joint and v2 pure-CER adapters (the latter is an intentional comparison). Historical Belief/RiskKV checkpoint schemas are retired. Explicit warm-start override is STAGE1_ADAPTER / --stage1_adapter; normal `stage2` derives it from EVIDENCE_CKPT.
