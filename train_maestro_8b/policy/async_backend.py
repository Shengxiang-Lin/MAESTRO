"""Native stable TRL AsyncGRPO + PEFT. Independent of the synchronous Unsloth backend."""
from __future__ import annotations

import argparse
from dataclasses import fields
from importlib.metadata import version
import json
import os
from pathlib import Path

from train_maestro_8b.policy import grpo_runtime as runtime

TRL_VERSION = "1.18.0"
VLLM_VERSION = "0.32.0"


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(runtime.DEFAULT_CONFIG))
    p.add_argument("--output-dir", required=True)
    p.add_argument("--model")
    p.add_argument("--train-file")
    p.add_argument("--server-port", type=int, default=8001)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--max-train-rows", type=int, default=0)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-staleness", type=int, default=1)
    p.add_argument("--max-concurrent-rollouts", type=int, default=16)
    p.add_argument("--check", action="store_true")
    return p


def config(args):
    overrides = {("paths", "output_dir"): args.output_dir}
    for attr, key in (("model", "model"), ("train_file", "train_parquet")):
        if getattr(args, attr):
            overrides[("paths", key)] = getattr(args, attr)
    cfg = runtime.load_config(args.config, overrides=overrides)
    if cfg["paths"]["output_dir"] == runtime.load_config(args.config)["paths"]["output_dir"]:
        raise ValueError("Async output must be separate from synchronous checkpoint directory")
    if (args.max_steps != -1 and args.max_steps < 1 or args.max_train_rows < 0
            or args.epochs < 1 or args.lr <= 0 or args.grad_accum < 1
            or args.max_staleness < 1 or not 1 <= args.server_port <= 65535
            or args.max_concurrent_rollouts < cfg["rollout"]["num_generations"]):
        raise ValueError("Invalid asynchronous training configuration")
    return cfg


def training_kwargs(cfg, args):
    r, t, m = cfg["rollout"], cfg["training"], cfg["model"]
    return dict(
        output_dir=str(cfg["paths"]["output_dir"]), dtype="bfloat16", bf16=True,
        num_generations=r["num_generations"], max_completion_length=r["max_completion_tokens"],
        temperature=r["temperature"], top_p=r["top_p"], top_k=0,
        vllm_server_base_url=f"http://127.0.0.1:{args.server_port}",
        token_budget=m["max_seq_length"],
        max_concurrent_rollouts=args.max_concurrent_rollouts,
        max_staleness=args.max_staleness, weight_sync_steps=1,
        epsilon=t["clip_range"], epsilon_high=0.28, score_centering=False,
        vllm_importance_sampling_clip_min=0.5, vllm_importance_sampling_clip_max=5.0,
        per_device_train_batch_size=1, gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr, num_train_epochs=args.epochs, max_steps=args.max_steps,
        lr_scheduler_type="constant", warmup_steps=0,
        optim="adamw_torch_fused", weight_decay=t["weight_decay"],
        max_grad_norm=t["max_grad_norm"], seed=t["seed"], gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        save_steps=t["save_steps"], save_total_limit=2, logging_steps=1,
        report_to="none", remove_unused_columns=False, log_completions=False,
        ddp_find_unused_parameters=False,
    )


def check_versions():
    for package, required in (("trl", TRL_VERSION), ("vllm", VLLM_VERSION)):
        actual = version(package)
        if actual != required:
            raise RuntimeError(f"Async profile requires {package}=={required}, found {actual}; use a separate environment")
    from trl import AsyncGRPOConfig, AsyncGRPOTrainer
    return AsyncGRPOConfig, AsyncGRPOTrainer


def prepare(cfg, args):
    from train_maestro_8b.policy.trl_reward_adapter import (
        load_private_states, select_scorable_rows, prompt_lookup,
    )
    from train_maestro_8b.policy.global_judge_context import load_global_contexts
    from train_maestro_8b.policy.async_reward import AsyncGlobalReward, policy_rows
    paths = cfg["paths"]
    runtime.verify_prepared_global_context(paths["train_parquet"])
    private = paths["train_parquet"].parent / "private"
    states = load_private_states(private / "decision_reward_states.jsonl")
    rows, alignment = select_scorable_rows(runtime.load_dataset_rows(paths["train_parquet"]), states)
    if args.max_train_rows:
        if args.max_train_rows > len(rows):
            raise ValueError("Requested pilot rows exceed aligned data")
        rows = rows[:args.max_train_rows]
    prompts = prompt_lookup(rows)
    contexts, audit = load_global_contexts(
        scenes_path=private / "scenes.jsonl", claim_states_path=private / "claim_state_supervision.jsonl",
        private_states=states, rows=rows,
    )
    j = cfg["judge"]
    reward = AsyncGlobalReward(
        prompts=prompts, contexts=contexts, num_generations=cfg["rollout"]["num_generations"],
        diagnostics_path=paths["output_dir"] / "reward_diagnostics.jsonl",
        judge_kwargs=dict(registry_path=str(j["registry"]), model=j["model"],
                          api_key_env=j["api_key_env"], workers=j["workers"], timeout=j["timeout"],
                          retries=j["retries"], cache_path=str(paths["output_dir"] / "judge_cache_v7.jsonl")),
    )
    print("[MAESTRO/Async] " + json.dumps({"alignment": alignment, "selected": len(rows), "context": audit}), flush=True)
    return rows, policy_rows(rows), reward


def main(argv=None):
    args = parser().parse_args(argv)
    cfg = config(args)
    kwargs = training_kwargs(cfg, args)
    Config, Trainer = check_versions()
    unknown = set(kwargs) - {f.name for f in fields(Config)}
    if unknown:
        raise RuntimeError(f"Installed AsyncGRPOConfig does not support: {sorted(unknown)}")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(cfg["paths"]["model"]))
    rows, dataset_rows, reward = prepare(cfg, args)
    runtime.check_prompt_lengths(rows, tokenizer, cfg["rollout"]["max_prompt_tokens"])
    if not os.environ.get(cfg["judge"]["api_key_env"]):
        raise RuntimeError("Missing Judge API key: " + cfg["judge"]["api_key_env"])
    print("[MAESTRO/Async] " + json.dumps(kwargs), flush=True)
    if args.check:
        print("[MAESTRO/Async] Data, tokenizer, dependency/interface and Judge key preflight passed; no API call or GPU/kernel test performed.", flush=True)
        return
    from datasets import Dataset
    from peft import LoraConfig
    from train_maestro_8b.policy.global_judge import RUBRIC_VERSION
    model = cfg["model"]
    training_args = Config(**kwargs)
    lora = LoraConfig(r=model["lora_rank"], lora_alpha=model["lora_alpha"],
                      lora_dropout=model["lora_dropout"], target_modules=model["lora_target_modules"],
                      task_type="CAUSAL_LM", bias="none")
    trainer = Trainer(model=str(cfg["paths"]["model"]), args=training_args,
                      processing_class=tokenizer, train_dataset=Dataset.from_list(dataset_rows),
                      peft_config=lora, reward_funcs=reward)
    trainer.train()
    dest = cfg["paths"]["output_dir"] / "final_adapter"
    trainer.save_model(str(dest))
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(str(dest))
        (cfg["paths"]["output_dir"] / "stage2_async_training.json").write_text(json.dumps({
            "trainer": "trl.AsyncGRPOTrainer", "trl": TRL_VERSION, "vllm": VLLM_VERSION,
            "rubric_version": RUBRIC_VERSION, "reference_kl": 0, "training_args": kwargs,
            "selected_rows": len(rows), "global_step": trainer.state.global_step,
            "source": str(cfg["paths"]["train_parquet"]),
        }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
