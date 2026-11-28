# Stage 1 — Deterministic Counterfactual Evidence Thinking (v7)

The exact original O1 user message comes from unified/decisions.jsonl.
Use views/decision_pairs.jsonl for same-Scene same-round pairing.
Reconstruct delivered pre-action history from cases.jsonl and use frozen
private sidecars to locate and verify public witnesses offline. No hidden
graph, fault label, future result, reference action, auxiliary question,
or other-side history enters the student prompt.

Reuse the deterministic public implication verifier. For each side, the
target is its verified statement with a shared, explicit locator such as
"Evidence from round 2, report 1: ...". Do not invent task impact or
additional conclusions. If a grounded statement is unavailable on either
side, reject the pair and audit the reason. No external LLM calls, teacher
or critic, generated reasoning, caches, or separate pilot.

Score a partial Thinking sequence under the actual Qwen3 thinking-enabled
chat template. Predict the opening marker only if the template does not
already supply it, followed by the implication. No closing Thinking marker,
EOS, or action JSON: the partial target does not prescribe when to stop
thinking. This is local evidence supervision, not a full reasoning trace
or proof that task relevance and action selection will generalize.

Train only LoRA with the original frozen LM head. Keep SFT plus verified
direction-specific counterfactual ranking; another side's implication
is a negative only where public incompatibility is established. One side
per pair per epoch, switched in the next epoch. Default one epoch.
Validation scores both directions; evaluate actual O1 generation separately.

Tokenization reuses exact native prefixes within a bounded cache; full sequence
boundary checks remain mandatory on cache misses. Both check and training use
an atomic compressed JSONL token cache keyed by source content, split mapping,
tokenizer backend/template and version. It is independent of CF weight and
length filtering; progress and HIT/MISS are logged. No pickle or model weights.

One export produces train/val/test JSONL, summary, pair audit, Scene split
and examples.json (up to five train pairs per scenario). No action pools
or teacher metadata. v7 must be exported from the original unified data,
not older derived data. The shared dataset command adds private GRPO metadata and context without changing CER files. Stage2 uses the Untrusted members of those same pairs; reward logic remains unchanged. Older adapter
manifest schemas remain loadable for historical comparisons.

Stage1 periodic native checkpoints default to every 100 optimizer steps with
rolling retention of 3. Each contains adapter and optimizer/scheduler/RNG
state plus a resume manifest; validation remains epoch-based. Final adapter
and root manifest are unchanged. See the run README for resume controls.

Stage1 training/data/runtime defaults live in `config.yaml` in this directory.
Use the pipeline's named model profiles to avoid repeating shell exports.
