"""Map explicit Stage2 overrides to the single YAML configuration.

The pipeline resolves defaults with this mapping; direct Python CLI uses the
same fields and never substitutes independent hyperparameter defaults.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex

from train_maestro_8b.policy import grpo_runtime as runtime

# CLI destination, YAML section/key, shell override name, CLI conversion.
OPTIONS = (
    ("epochs", "training", "epochs", "GRPO_EPOCHS", float),
    ("max_steps", "training", "max_steps", "GRPO_MAX_STEPS", int),
    ("lr", "training", "learning_rate", "GRPO_LR", float),
    ("weight_decay", "training", "weight_decay", "GRPO_WEIGHT_DECAY", float),
    ("max_grad_norm", "training", "max_grad_norm", "GRPO_MAX_GRAD_NORM", float),
    ("optim", "training", "optim", "GRPO_OPTIM", str),
    ("kl_coef", "training", "kl_coef", "GRPO_KL_COEF", float),
    ("clip_epsilon", "training", "clip_range", "GRPO_CLIP_EPSILON", float),
    ("warmup_ratio", "training", "warmup_ratio", "GRPO_WARMUP_RATIO", float),
    ("seed", "training", "seed", "GRPO_SEED", int),
    ("lora_rank", "model", "lora_rank", "GRPO_LORA_RANK", int),
    ("lora_alpha", "model", "lora_alpha", "GRPO_LORA_ALPHA", int),
    ("save_steps", "training", "save_steps", "GRPO_SAVE_STEPS", int),
    ("logging_steps", "training", "logging_steps", "GRPO_LOGGING_STEPS", int),
    ("temperature", "rollout", "temperature", "GRPO_TEMPERATURE", float),
    ("num_generations", "rollout", "num_generations", "GRPO_GENERATIONS", int),
    ("micro_batch_size", "training", "per_device_train_batch_size", "DA_MICRO_BATCH", int),
    ("gradient_accumulation_steps", "training", "gradient_accumulation_steps", "DA_GRAD_ACCUM", int),
    ("max_length", "rollout", "max_prompt_tokens", "GRPO_MAX_PROMPT_TOKENS", int),
    ("max_new_tokens", "rollout", "max_completion_tokens", "GRPO_MAX_NEW_TOKENS", int),
    ("vllm_memory_utilization", "rollout", "gpu_memory_utilization", "GRPO_VLLM_MEMORY_UTILIZATION", float),
    ("judge_workers", "judge", "workers", "GRPO_JUDGE_WORKERS", int),
    ("judge_model", "judge", "model", "GRPO_JUDGE_MODEL", str),
    ("judge_api_key_env", "judge", "api_key_env", "GRPO_JUDGE_API_KEY_ENV", str),
    ("judge_registry", "judge", "registry", "GRPO_JUDGE_REGISTRY", str),
    ("judge_timeout", "judge", "timeout", "GRPO_JUDGE_TIMEOUT", float),
    ("judge_retries", "judge", "retries", "GRPO_JUDGE_RETRIES", int),
)


def resolve_cli(args):
    """Return validated config and populate args with effective values."""
    overrides = {}
    for dest, section, key, _, _ in OPTIONS:
        value = getattr(args, dest, None)
        if value is not None:
            overrides[(section, key)] = value
    for dest, key in (("model", "model"), ("train_file", "train_parquet"),
                      ("output_dir", "output_dir")):
        value = getattr(args, dest, None)
        if value is not None:
            overrides[("paths", key)] = value
    cfg = runtime.load_config(args.config, overrides=overrides)
    for dest, section, key, _, _ in OPTIONS:
        value = cfg[section][key]
        setattr(args, dest, str(value) if isinstance(value, Path) else value)
    for dest, key in (("model", "model"), ("train_file", "train_parquet"),
                      ("output_dir", "output_dir")):
        setattr(args, dest, str(cfg["paths"][key]))
    return cfg


def shell_defaults(config, run_root=None):
    """Print safely quoted shell assignments; only the pipeline consumes them."""
    cfg = runtime.load_config(config)
    values = {env: cfg[section][key] for _, section, key, env, _ in OPTIONS}
    values["MODEL"] = cfg["paths"]["model"]
    values["DA_DATA"] = (Path(run_root) / "stage2_da" if run_root
                         else cfg["paths"]["train_parquet"].parent)
    values["DA_GRPO_CKPT"] = (Path(run_root) / "checkpoints/stage2-global-v7-untrusted-grpo"
                              if run_root else cfg["paths"]["output_dir"])
    for key, value in values.items():
        print(f'{key}=${{{key}:-{shlex.quote(str(value))}}}')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(runtime.DEFAULT_CONFIG))
    parser.add_argument("--run-root", default=None)
    args = parser.parse_args(argv)
    shell_defaults(args.config, args.run_root)


if __name__ == "__main__":
    main()
