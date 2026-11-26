# MAESTRO 8B training

Two stages use the same Qwen3-8B LoRA projections:

1. **Counterfactual Evidence Representation Learning**: frozen base, train LoRA and small evidence heads using Claim state, relation and paired revision/consistency supervision from the frozen unified Environment export. No expert Action SFT, oracle fault classification or modified KV cache.
2. **Global Recovery-aware GRPO**: initialize the same LoRA from Stage1, discard auxiliary heads, optimize one-round Orchestra-o1 actions using Unsloth + TRL GRPOTrainer + vLLM. The Global Judge alone sees the private evaluation context. This is a one-step reward, not executed trajectory return.

See [Stage1](belief/README.md) and [run instructions](run/README.md). The pure Global GRPO control is still available through the explicit Stage2-only commands with no Stage1 adapter. Old report-level Belief and RiskKV experiments are retired; retrieve historical code from Git history if needed.

Default Stage2 reward: 0.10 format + 0.15 task/tool + 0.35 evidence awareness + 0.40 global orchestration. Semantic scores are 0–10; invalid O1 structure gets -1. Judge-confirmed severe and critical failures cap the reward at 0.39 and 0.19. The evaluator separates visible evidence from private source truth, accepts alternative feasible task decompositions, and assesses actual one-step scheduling opportunities. Use fresh v7 caches and checkpoints; do not resume earlier Judge GRPO runs.

Old hybrid, deterministic and DA reward routes are retired from this trainer; independent baselines and Environment audit code are unchanged.

Stage2 train/val/test use only reviewed, scorable Untrusted next decisions. Trusted decisions and Clean/Faulty pairs remain in the unified export for Stage1; Stage2 retains the actual history of each Untrusted decision, and both stages share the original Scene split. Rebuild old mixed-source Stage2 Parquet with --overwrite. Default GPU topology is one vLLM server GPU (0) and three DDP trainer GPUs (1–3).
