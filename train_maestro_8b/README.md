# MAESTRO 8B training

Two stages use the same Qwen3-8B LoRA projections:

1. **Counterfactual Evidence Representation Learning**: frozen base, train LoRA and small evidence heads using typed binary Evidence Units and paired cosine-margin contrast from the frozen unified Environment export. No expert Action SFT, oracle fault classification or modified KV cache.
2. **Global Recovery-aware GRPO**: initialize the same LoRA from Stage1, discard the shared auxiliary Head, optimize one-round Orchestra-o1 actions using Unsloth + TRL GRPOTrainer + vLLM. The Global Judge alone sees the private evaluation context. This is a one-step reward, not executed trajectory return.

See [Stage1](belief/README.md) and [run instructions](run/README.md). The pure Global GRPO control is still available through the explicit Stage2-only commands with no Stage1 adapter. Old report-level Belief and RiskKV experiments are retired; retrieve historical code from Git history if needed.

Default Stage2 reward: valid Action receives 0.10 format + 0.15 task/tool + 0.15 evidence + 0.25 recovery + 0.35 global scheduling, with semantic scores normalized from 0–10. Invalid JSON/contract gets -1. Other reward modes are controlled ablations. No code from baseline/da-grpo is imported.
