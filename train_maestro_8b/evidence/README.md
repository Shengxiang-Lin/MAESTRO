# Stage 1 — Counterfactual Evidence Thinking (v6)

The input is the exact original O1 user message from unified/decisions.jsonl.
Pair via views/decision_pairs.jsonl and reuse the existing Scene split.
Ground evidence against the delivered pre-action history reconstructed from
cases.jsonl. The frozen private sidecars locate and validate public witnesses
offline; no private graph, fault label, future result, reference action,
auxiliary Evidence Question or other-side history is passed to the student.

A configurable offline author (default qwen3.7-plus) receives the original
prompt, verified public statement and report locations. It writes a concise
task-aware evidence analysis, preserving the verified statement verbatim.
An independent review request checks factual grounding, uncertainty, task
relevance and absence of action imitation. Both sides must pass; rejected
pairs are audited, transport failure aborts without invented labels.
The author and reviewer use the same configured model by default; this is
not a proof of semantic correctness. Review a stratified train-only pilot
before full export. Separate versioned API caches retain successful requests.

Train under Qwen3's thinking-enabled chat template. Predict the opening
Thinking marker if the template has not already supplied it, natural-language
analysis and closing marker. Do not append EOS or Action JSON. The native LM
head is frozen; only LoRA receives gradients. SFT + direction-specific
counterfactual sequence ranking; use the other side's analysis as a negative
only when the public verifier establishes incompatibility. The verified
statement is retained to preserve that proof; it does not establish all
other reasoning claims. One side per pair per epoch, complementary next epoch.
Validation scores both directions. Free generation and actual orchestration
must be evaluated separately; likelihood is not task success.

No legacy action pools, auxiliary question inputs, action loss, completion
replacement or old action diagnostic script. Stage2 continues to use the
original unified data and Scene split. Existing v5/v4/v3/v2 adapter manifests
remain loadable for historical comparisons; newly exported v6 data cannot
be mixed with previous Stage1 data. See ../run/README.md.
