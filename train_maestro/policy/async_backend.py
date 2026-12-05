"""Native TRL AsyncGRPO + PEFT (stable or experimental API)."""
from __future__ import annotations

import argparse
from dataclasses import fields
from importlib.metadata import version
from importlib import import_module
import json
import os
from pathlib import Path

from train_maestro.policy import grpo_runtime as runtime

# Capability profiles follow upstream v1.15 and v1.18, not local package pins.


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=os.environ.get("DA_GRPO_CONFIG") or str(runtime.DEFAULT_CONFIG))
    p.add_argument("--output-dir", required=True)
    p.add_argument("--model", default=os.environ.get("MODEL") or None)
    data_root = os.environ.get("DA_DATA")
    train_file = os.environ.get("DA_TRAIN_FILE")
    if not train_file and data_root:
        root = Path(data_root)
        train_file = str(root / "train.parquet")
    p.add_argument("--train-file", default=train_file or None)
    p.add_argument("--server-port", type=int, default=8001)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--max-train-rows", type=int, default=0)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-staleness", type=int, default=1)
    p.add_argument("--max-concurrent-rollouts", type=int, default=32)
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


def training_kwargs(cfg, args, *, profile="stable"):
    r, t, m = cfg["rollout"], cfg["training"], cfg["model"]
    result = dict(
        output_dir=str(cfg["paths"]["output_dir"]), dtype="bfloat16", bf16=True,
        num_generations=r["num_generations"], max_completion_length=r["max_completion_tokens"],
        temperature=r["temperature"], top_p=r["top_p"], top_k=0,
        vllm_server_base_url=f"http://127.0.0.1:{args.server_port}",
        token_budget=m["max_seq_length"],
        max_staleness=args.max_staleness, weight_sync_steps=1,
        epsilon=t["clip_range"], epsilon_high=0.28,
        per_device_train_batch_size=1, gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr, num_train_epochs=args.epochs, max_steps=args.max_steps,
        lr_scheduler_type="constant", warmup_steps=0,
        optim="adamw_torch_fused", weight_decay=t["weight_decay"],
        max_grad_norm=t["max_grad_norm"], seed=t["seed"], gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        save_steps=t["save_steps"], save_total_limit=2, logging_steps=1,
        report_to="none", remove_unused_columns=False, log_completions=False,
        disable_tqdm=True,  # Keep Trainer metric logging; render epoch progress in prompt groups.
        ddp_find_unused_parameters=False,
    )

    if profile == "stable":
        result.update(max_concurrent_rollouts=args.max_concurrent_rollouts,
                      score_centering=False, vllm_importance_sampling_clip_min=0.5,
                      vllm_importance_sampling_clip_max=5.0)
    elif profile == "experimental":
        # Upstream 1.15 uses old-policy token logprobs and clipped GRPO,
        # but not the newer importance-ratio masking / score centering.
        result.update(max_inflight_tasks=args.max_concurrent_rollouts,
                      queue_maxsize=max(32, 2 * args.max_concurrent_rollouts))
    else:
        raise ValueError("Unknown native async API profile: " + profile)
    return result


def detect_profile(config_class):
    names = {f.name for f in fields(config_class)}
    modern = {"max_concurrent_rollouts", "score_centering",
              "vllm_importance_sampling_clip_min", "vllm_importance_sampling_clip_max"}
    legacy = {"max_inflight_tasks", "queue_maxsize"}
    if modern <= names:
        return "stable"
    if legacy <= names and not (modern & names):
        return "experimental"
    raise RuntimeError("Unsupported AsyncGRPOConfig capabilities; inspect the installed TRL interface")


def check_versions():
    from packaging.version import Version
    trl_v, vllm_v = version("trl"), version("vllm")
    if Version(trl_v) < Version("1.15.0"):
        raise RuntimeError(f"TRL {trl_v} predates the supported async profiles (>=1.15)")
    module_name = "trl" if Version(trl_v) >= Version("1.18.0") else "trl.experimental.async_grpo"
    module = import_module(module_name)
    Config, Trainer = module.AsyncGRPOConfig, module.AsyncGRPOTrainer
    profile = detect_profile(Config)
    minimum = "0.23.0" if profile == "stable" else "0.22.0"
    if Version(vllm_v) < Version(minimum):
        raise RuntimeError(f"Native {profile} async requires vLLM>={minimum}, found {vllm_v}")
    tf_v = version("transformers")
    if Version(tf_v) < Version("5.2.0"):
        raise RuntimeError(f"Native async requires Transformers>=5.2.0, found {tf_v}")
    actual = {"trl": trl_v, "vllm": vllm_v, "transformers": tf_v,
              "profile": profile, "trainer": module_name + ".AsyncGRPOTrainer",
              "importance_ratio_masking": profile == "stable"}
    print("[MAESTRO/Async] detected " + json.dumps(actual), flush=True)
    if profile == "experimental":
        print("[MAESTRO/Async] Native experimental trainer: upstream v1.15 hardcodes FlashAttention 3; "
              "Blackwell (RTX 6000D) may require stable TRL with FA4. "
              "No kernel monkeypatch or synthetic fallback is applied.", flush=True)
    return Config, Trainer, actual


def prepare(cfg, args, *, skip_failed_groups=False):
    from train_maestro.policy.trl_reward_adapter import (
        load_private_states, select_scorable_rows, prompt_lookup,
    )
    from train_maestro.policy.global_judge_context import load_global_contexts
    from train_maestro.policy.async_reward import AsyncGlobalReward, policy_rows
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
    sources = {json.loads(row["extra_info_json"])["sample_id"]:
               json.loads(row["extra_info_json"])["source"] for row in rows}
    reward = AsyncGlobalReward(
        prompts=prompts, contexts=contexts, sources=sources, num_generations=cfg["rollout"]["num_generations"],
        diagnostics_path=paths["output_dir"] / "reward_diagnostics.jsonl",
        skip_failed_groups=skip_failed_groups,
        judge_kwargs=dict(registry_path=str(j["registry"]), model=j["model"],
                          api_key_env=j["api_key_env"], workers=j["workers"], timeout=j["timeout"],
                          retries=j["retries"], cache_path=str(paths["output_dir"] / "judge_cache_v9.jsonl")),
    )
    print("[MAESTRO/Async] " + json.dumps({"alignment": alignment, "selected": len(rows), "context": audit}), flush=True)
    return rows, policy_rows(rows), reward


def main(argv=None):
    args = parser().parse_args(argv)
    cfg = config(args)
    Config, Trainer, actual = check_versions()
    kwargs = training_kwargs(cfg, args, profile=actual["profile"])
    unknown = set(kwargs) - {f.name for f in fields(Config)}
    if unknown:
        raise RuntimeError(f"Installed AsyncGRPOConfig does not support: {sorted(unknown)}")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(cfg["paths"]["model"]))
    rows, dataset_rows, reward = prepare(cfg, args, skip_failed_groups=actual["profile"] == "stable")
    runtime.check_prompt_lengths(rows, tokenizer, cfg["rollout"]["max_prompt_tokens"])
    if not os.environ.get(cfg["judge"]["api_key_env"]):
        raise RuntimeError("Missing Judge API key: " + cfg["judge"]["api_key_env"])
    print("[MAESTRO/Async] " + json.dumps(kwargs), flush=True)
    if args.check:
        print("[MAESTRO/Async] Data, tokenizer, dependency/interface and Judge key preflight passed; no API call or GPU/kernel test performed.", flush=True)
        return
    from datasets import Dataset
    from peft import LoraConfig
    from train_maestro.policy.global_judge import RUBRIC_VERSION
    model = cfg["model"]
    training_args = Config(**kwargs)
    lora = LoraConfig(r=model["lora_rank"], lora_alpha=model["lora_alpha"],
                      lora_dropout=model["lora_dropout"], target_modules=model["lora_target_modules"],
                      task_type="CAUSAL_LM", bias="none")
    trainer = Trainer(model=str(cfg["paths"]["model"]), args=training_args,
                      processing_class=tokenizer, train_dataset=Dataset.from_list(dataset_rows),
                      peft_config=lora, reward_funcs=reward)
    from train_maestro.policy.async_progress import add_progress_callback
    add_progress_callback(trainer)
    trainer.train()
    dest = cfg["paths"]["output_dir"] / "final_adapter"
    trainer.save_model(str(dest))
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(str(dest))
        (cfg["paths"]["output_dir"] / "stage2_async_training.json").write_text(json.dumps({
            **actual,
            "rubric_version": RUBRIC_VERSION, "reference_kl": 0, "training_args": kwargs,
            "selected_rows": len(rows), "global_step": trainer.state.global_step,
            "source": str(cfg["paths"]["train_parquet"]),
        }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
