# Stage 1 — Untrusted-centered Counterfactual Evidence Reasoning (CER)

The frozen Unified Dataset is the only input. One published Untrusted decision
is one candidate training row. Every original pair is recorded in
pair_audit.jsonl, including skipped rows. Clean is an offline matched reference,
not a second prediction target or training context.

Export schema maestro.counterfactual_evidence_reasoning.v2:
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
One or two candidate forwards per row; no Clean history goes through the trainer.
Only LoRA transfers to Stage2. Scenario is retained solely for audit/evaluation.

Run evidence-export, review summary.json and train-only examples.json, then
smoke-test evidence-train in a fresh checkpoint directory. Re-export v1 data;
v2 trainer does not accept the old contexts-array schema. No Environment
regeneration or LLM calls are required. clean_val.jsonl and clean_test.jsonl
contain separate grounded held-out reference examples for future evaluation;
the trainer does not consume these files. Validation reports Untrusted NLL,
one-way pair accuracy and margin, not free-generation exact match or task success.

Natural delivery parsing accepts complete counted/bulleted candidate sets, explicit entity-bound observation lists, and whole short entity labels. A verbatim opaque Result reference is separately audited as literal_delivery; it is never sufficient for ranking. Explicit identical ratio assignments can support a direct comparison independently of report formatting. No upstream key or missing filter value is filled from task instructions alone.
