# MAESTRO 8B training

Two stages use the same Qwen3-8B LoRA projections:

1. **Counterfactual Evidence Reasoning (CER)**: frozen Qwen3-8B and native LM head, train only LoRA using Untrusted evidence implications and validated one-way counterfactual likelihood ranking. Jointly supervise the original reviewed Untrusted O1 reference action with its original prompt. No state classes or auxiliary heads.
2. **Global Recovery-aware GRPO**: initialize the same LoRA from Stage1, optimize one-round Orchestra-o1 actions using Unsloth + TRL GRPOTrainer + vLLM. The Global Judge alone sees the private evaluation context. This is a one-step reward, not executed trajectory return.

See [Stage1](evidence/README.md) and [run instructions](run/README.md). The pure Global GRPO control is still available through the explicit Stage2-only commands with no Stage1 adapter. Old report-level Belief and RiskKV experiments are retired; retrieve historical code from Git history if needed.

Default Stage2 reward: 0.10 format + 0.15 task/tool + 0.35 evidence awareness + 0.40 global orchestration. Semantic scores are 0–10; invalid O1 structure gets -1. Judge-confirmed severe and critical failures cap the reward at 0.39 and 0.19. The evaluator separates visible evidence from private source truth, accepts alternative feasible task decompositions, and assesses actual one-step scheduling opportunities. Use fresh v7 caches and checkpoints; do not resume earlier Judge GRPO runs.

Old hybrid, deterministic and DA reward routes are retired from this trainer; independent baselines and Environment audit code are unchanged.

Stage2 train/val/test use only reviewed, scorable Untrusted next decisions. Trusted decisions remain offline paired references for Stage1; both stages train on Untrusted decisions, and both stages share the original Scene split. Rebuild old mixed-source Stage2 Parquet with --overwrite. Default GPU topology is one vLLM server GPU (0) and three DDP trainer GPUs (1–3).
