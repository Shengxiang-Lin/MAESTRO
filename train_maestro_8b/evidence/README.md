# Stage 1 — Counterfactual Evidence Reasoning (CER)

The frozen Unified Dataset is the only input. Original Environment journals,
old belief export and State labels are not used. The exporter aligns
each accepted paired decision to the exact public history, reuses existing
public report checks, and creates a neutral evidence question with a short
natural-language implication independently supported by each side. Only
validated incompatible exchanged implications receive bidirectional ranking.
Unknown/ambiguous checks are excluded or retained as prediction-only;
they are never treated as a negative. Scenario and report references are
audit metadata, not model labels. All splits group by Scene.

Run evidence-export, inspect summary.json, then smoke-test evidence-train.
See ../run/README.md. Inspect actual rows before full training; the narrow
parsers deliberately abstain rather than infer hidden evidence. Full dataset
coverage and 8B GPU memory are not guaranteed by unit tests.

The native LM head is frozen. Each answer's score is mean token log
probability, including EOS. Prediction is the negative mean matched score;
ranking is the mean softplus of the two reversed-context score margins.
No logits are produced for prompt positions. Four candidate forwards for
a ranking pair are checkpointed and recomputed. Non-ranking rows evaluate
only matched contexts. Only LoRA parameters transfer to Stage2. Per-epoch
and final adapters have a manifest. Existing legacy adapters can still be
loaded explicitly by Stage2 for historical comparisons; the old training
route is retired. No optimizer resume is claimed by these adapter exports.

Validation reports conditional answer NLL, pairwise and both-directions
ranking accuracy, mean margin and scenario-level coverage. These are not
free-generation exact match or end-to-end task success. No test-set
selection is performed.
