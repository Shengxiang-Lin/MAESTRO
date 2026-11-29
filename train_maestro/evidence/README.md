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

## v8 pilot — evidence-to-action transition

v7 remains the default and its data/checkpoints are not rewritten. Select the independent experiment with `EVIDENCE_CONFIG=train_maestro/evidence/config_v8.yaml`. Run `pipeline.sh dataset` then `evidence-check PROFILE`, `evidence-smoke PROFILE` (20 steps) before full training. The paired prompts/splits and Stage2 alignment remain unchanged. New targets add assignment-grounded task impact and conditional readiness. Full response supervision is restricted to contract-bound, scorable reference actions with public identifiers (completion additionally requires an explicit visible answer). Missing/unverified actions remain transition-only, and the audit reports rejection reasons and coverage by direction and scenario. This is a conservative filter, not a semantic proof of every action's free text. No extra teacher API calls. Inspect coverage and train-only examples before training.

The v8 loss is the existing evidence likelihood + directional ranking (0.3) plus token-normalized transition NLL (1.0) and native thinking closure/action/assistant terminator NLL (0.5 when available). Evidence-only candidates retain the exact v7 scoring; continuation adds a checkpointed forward with separate token spans. Boundary-straddling tokens belong to the later span. The native Qwen terminator is verified, not guessed from generation EOS metadata. v7 resume signatures remain unchanged. v8 weights can be ablated via the direct trainer flags `--transition_weight` and `--generation_weight`. Checkpoint output and cache are isolated by data/config. Coverage and free generation, not teacher-forced loss alone, must be inspected before full training.

The v8 YAML also owns the two new loss weights. Generation preservation explicitly upweights the native closure and assistant terminator: half full-generation token mean, half mean of the two boundary tokens. No closure is fabricated for a partial row. The audit includes action-type counts; if complete actions are rare, do not infer that the policy has retained completion behavior. The extra continuation forward increases compute; a GPU smoke is required.

After the 20-step smoke, run matched prompts on the idle local vLLM server (base and adapter must be registered):

```bash
python -m train_maestro.evidence.evaluate_generation \\
  --data workspace/maestro/final_cer_2000_v8/stage1_cer/val.jsonl \\
  --models maestro-stage1-base maestro-stage1-lora \\
  --per-scenario 4 --max-tokens 2048 \\
  --output-dir workspace/maestro/final_cer_2000_v8/generation-smoke
````

Run sequentially after existing requests drain; responses and aggregate/per-scenario metrics are saved. The JSON validity metric checks the O1 surface contract, not task correctness. A separate answer channel is a closure proxy, not proof that the literal closing token was returned. Evidence/impact references are retained for manual inspection, not fed into the request. This is an independent post-checkpoint evaluation, not a GPU training callback.
