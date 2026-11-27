# Stage 1 — Counterfactual evidence + balanced orchestration

The frozen Unified Dataset is the only source. Export schema
`maestro.counterfactual_evidence_reasoning.v4` preserves the existing evidence
construction, including the same Untrusted context, Clean counterfactual
implication, eligibility mask, and per-pair audit. Clean evidence histories
are not evidence training inputs. Reported projections are not independent
verification; ambiguous cases remain prediction-only or are skipped.

The independent `action_train.jsonl` selects reviewed original O1 prompts
and JSON reference actions from the same training Scene split. The fixed
40:40:20 normal/recovery/completion quotas use deterministic largest-remainder
rounding, without replacement. The action count equals the evidence train count.
No clean context is inserted into the evidence prompt; the clean O1 prompts
are used only for normal delegation and completion supervision. No oracle or
future report is added. Val/test action files contain **all** reviewed decisions
in the corresponding held-out Scenes. `summary.json` records available and
selected counts by category, including unreviewed exclusions.

The original frozen LM head computes target-only mean log likelihood. The
objective remains prediction + cf_weight * ranking + action_weight * action_nll
(default 0.3 and 1.0). The two training pools are zipped solely to batch one
evidence row and one independent action row per item. There is no semantic
pairing requirement and no additional training forward. Overlong training
rows or unavailable category quotas fail explicitly rather than truncating,
oversampling or silently changing the budget. Validation evaluates each pool
once and reports separate means, evidence scenario and action category metrics.

Re-export to a fresh run root using the original splits.json. Start from the
base model, not the v3 recovery-only adapter. `EVIDENCE_ACTION_WEIGHT=0` and
`EVIDENCE_CF_WEIGHT=0` remain independent loss ablations. Stage2 can load v4,
v3 and v2 LoRA checkpoints; old dataset schemas are not accepted. Stage2's
Untrusted-only GRPO data and rewards are unchanged in this revision.

For held-out free-generation diagnostics (thinking enabled), use
`python -m train_maestro_8b.evidence.evaluate_actions --help`.
This checks the O1 output contract, completion recall and premature completion
proxy; it is not executed task success or a semantic judge of delegation quality.
