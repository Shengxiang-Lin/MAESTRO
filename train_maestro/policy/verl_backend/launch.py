"""Launch upstream V1 separate_async with MAESTRO's independent GRPO data and evidence-grounded Global Judge."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import yaml

from train_maestro.policy import grpo_runtime as runtime
from train_maestro.policy.global_judge import RUBRIC_VERSION

ROOT = Path(__file__).resolve().parents[3]
DEFAULT = Path(__file__).with_name("config.yaml")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("check", "pilot", "grpo", "stage2"))
    p.add_argument("--config", default=str(DEFAULT))
    p.add_argument("--grpo-config", default=os.environ.get("DA_GRPO_CONFIG") or str(runtime.DEFAULT_CONFIG))
    p.add_argument("--model", default=os.environ.get("MODEL"))
    p.add_argument("--train-file", default=os.environ.get("DA_TRAIN_FILE"))
    p.add_argument("--output-dir")
    p.add_argument("--stage1-adapter", default=os.environ.get("STAGE1_ADAPTER"))
    p.add_argument("--trainer-gpus", type=int)
    p.add_argument("--rollout-gpus", type=int)
    p.add_argument("--no-hybrid-switch", action="store_true")
    p.add_argument("--max-steps", type=int, default=0, help="Native weight-sync iterations, not optimizer steps")
    p.add_argument("--resume", action="store_true")
    return p.parse_args(argv)


def load_settings(args):
    settings = yaml.safe_load(Path(args.config).read_text())
    for key in ("trainer_gpus", "rollout_gpus"):
        value = getattr(args, key)
        if value is not None:
            settings[key] = value
    if args.no_hybrid_switch:
        settings["hybrid_switch"] = False
    s = settings
    for key in ("trainer_gpus", "rollout_gpus", "rollout_tp", "mini_batch_prompts",
                "parameter_sync_step", "save_optimizer_steps", "save_total_limit",
                "max_num_seqs", "max_off_policy_threshold", "epochs"):
        if type(s[key]) is not int or s[key] < 1:
            raise ValueError("Positive integer required: " + key)
    if s["rollout_gpus"] % s["rollout_tp"] or (
        s["hybrid_switch"] and s["trainer_gpus"] % s["rollout_tp"]
    ):
        raise ValueError("Rollout TP must divide both enabled GPU pools")
    if s["save_optimizer_steps"] % s["parameter_sync_step"]:
        raise ValueError("save_optimizer_steps must divide into whole sync iterations")
    if s["learning_rate"] <= 0 or args.max_steps < 0:
        raise ValueError("Invalid LR/max steps")
    for key in ("hybrid_gpu_memory_utilization", "standalone_gpu_memory_utilization"):
        if not 0 < s[key] < 1:
            raise ValueError("Invalid GPU memory fraction: " + key)
    return s


def check_adapter(path, model, model_cfg):
    if not path:
        return None
    path = Path(path).expanduser().resolve()
    manifest_path = path / "manifest.json"
    if not manifest_path.is_file():
        manifest_path = path.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    config = json.loads((path / "adapter_config.json").read_text())
    weights = path / "adapter_model.safetensors"
    if not weights.is_file():
        raise FileNotFoundError(weights)
    if manifest.get("schema") != "maestro.stage1_orchestration_sft_checkpoint.v1":
        raise ValueError("Expected a MAESTRO Stage1 SFT adapter")
    if (Path(manifest["base_model"]).expanduser().resolve() != Path(model).resolve()
        or manifest["lora_rank"] != model_cfg["lora_rank"]
        or manifest["lora_alpha"] != model_cfg["lora_alpha"]
        or config.get("r") != model_cfg["lora_rank"]
        or config.get("lora_alpha") != model_cfg["lora_alpha"]
        or set(config.get("target_modules") or []) != set(model_cfg["lora_target_modules"])):
        raise ValueError("Stage1 and Stage2 base/LoRA configuration mismatch")
    return str(path)


def hydra_overrides(cfg, settings, prepared, output, adapter, *, max_steps=0, resume=False):
    r, m, t = cfg["rollout"], cfg["model"], cfg["training"]
    s = settings
    batch = s["mini_batch_prompts"] * s["parameter_sync_step"]
    a, roll, mod = "actor_rollout_ref.actor.", "actor_rollout_ref.rollout.", "actor_rollout_ref.model."
    fsdp = a + "fsdp_config."
    vals = {
        "trainer.v1.trainer_mode": "separate_async",
        "trainer.v1.separate_async.num_warmup_batches": 1,
        "trainer.v1.separate_async.parameter_sync_step": s["parameter_sync_step"],
        "trainer.v1.separate_async.hybrid_rollout.enable_switch": s["hybrid_switch"],
        "trainer.v1.separate_async.hybrid_rollout.adaptive_switch_threshold": True,
        "trainer.v1.sampler.max_off_policy_threshold": s["max_off_policy_threshold"],
        "trainer.v1.sampler.max_off_policy_strategy": "drop",
        "transfer_queue.enable": True,
        "data.train_files": str(prepared / "train.parquet"),
        "data.val_files": str(prepared / "val.parquet"),
        "data.prompt_key": "prompt", "data.truncation": "error",
        "data.filter_overlong_prompts": False, "data.return_raw_chat": True,
        "data.max_prompt_length": r["max_prompt_tokens"],
        "data.max_response_length": r["max_completion_tokens"],
        "data.train_batch_size": batch, "data.gen_batch_size": 1,
        "data.dataloader_num_workers": 2,
        "algorithm.adv_estimator": "grpo", "algorithm.use_kl_in_reward": False,
        "algorithm.norm_adv_by_std_in_grpo": True,
        "algorithm.filter_groups.enable": True, "algorithm.filter_groups.metric": "reward",
        "algorithm.rollout_correction.bypass_mode": False,
        "algorithm.rollout_correction.rollout_is": "token",
        "algorithm.rollout_correction.rollout_is_threshold": 5.0,
        "actor_rollout_ref.hybrid_engine": s["hybrid_switch"],
        mod + "path": str(cfg["paths"]["model"]),
        mod + "use_remove_padding": True, mod + "enable_gradient_checkpointing": True,
        mod + "lora_rank": m["lora_rank"], mod + "lora_alpha": m["lora_alpha"],
        mod + "target_modules": list(m["lora_target_modules"]),
        # NCCL disaggregated transfer streams full merged tensors; the learner
        # remains PEFT LoRA, not full fine-tuning.
        mod + "lora.merge": True,
        mod + "lora_adapter_path": adapter,
        a + "strategy": "fsdp2", fsdp + "fsdp_size": -1,
        fsdp + "model_dtype": "bfloat16", fsdp + "dtype": "bfloat16",
        fsdp + "param_offload": s["hybrid_switch"], fsdp + "optimizer_offload": s["hybrid_switch"],
        fsdp + "use_torch_compile": False,
        a + "optim.lr": s["learning_rate"], a + "optim.lr_warmup_steps": 0,
        a + "optim.lr_scheduler_type": "constant", a + "optim.weight_decay": t["weight_decay"],
        a + "optim.clip_grad": t["max_grad_norm"],
        a + "ppo_mini_batch_size": s["mini_batch_prompts"], a + "ppo_epochs": 1,
        a + "use_dynamic_bsz": True, a + "ppo_max_token_len_per_gpu": m["max_seq_length"],
        a + "use_kl_loss": False, a + "entropy_coeff": 0,
        a + "clip_ratio_low": t["clip_range"], a + "clip_ratio_high": 0.28,
        a + "loss_agg_mode": "token-mean",
        "+actor_rollout_ref.actor.checkpoint.save_lora_only": True,
        roll + "name": "vllm", roll + "mode": "async",
        roll + "nnodes": 1, roll + "n_gpus_per_node": s["rollout_gpus"],
        roll + "tensor_model_parallel_size": s["rollout_tp"],
        roll + "gpu_memory_utilization": s["hybrid_gpu_memory_utilization"],
        roll + "standalone_gpu_memory_utilization": s["standalone_gpu_memory_utilization"],
        roll + "max_model_len": m["max_seq_length"],
        roll + "max_num_batched_tokens": m["max_seq_length"],
        roll + "max_num_seqs": s["max_num_seqs"], roll + "n": r["num_generations"],
        roll + "temperature": r["temperature"], roll + "top_p": r["top_p"],
        roll + "calculate_log_probs": True, roll + "log_prob_use_dynamic_bsz": True,
        roll + "log_prob_max_token_len_per_gpu": m["max_seq_length"],
        roll + "enable_chunked_prefill": True, roll + "enforce_eager": True,
        roll + "checkpoint_engine.backend": "nccl",
        roll + "checkpoint_engine.update_weights_bucket_megabytes": 512,
        "reward.num_workers": 1, "reward.reward_model.enable": False,
        "reward.reward_manager.source": "importlib",
        "reward.reward_manager.name": "MaestroRewardManager",
        "reward.reward_manager.module.path": "pkg://train_maestro.policy.verl_backend.manager",
        "trainer.logger": ["console"], "trainer.project_name": "MAESTRO",
        "trainer.experiment_name": output.name,
        "trainer.default_local_dir": str(output / "checkpoints"),
        "trainer.rollout_data_dir": str(output / "rollouts"),
        "trainer.val_before_train": False, "trainer.test_freq": -1,
        "trainer.save_freq": s["save_optimizer_steps"] // s["parameter_sync_step"],
        "trainer.max_actor_ckpt_to_keep": s["save_total_limit"],
        "trainer.resume_mode": "auto" if resume else "disable",
        "trainer.nnodes": 1, "trainer.n_gpus_per_node": s["trainer_gpus"],
        "trainer.total_epochs": s["epochs"],
        "ray_kwargs.ray_init.runtime_env.py_executable": sys.executable,
    }
    if max_steps:
        vals["trainer.total_training_steps"] = max_steps
    return [key + "=" + json.dumps(value, ensure_ascii=False, separators=(",", ":")) for key, value in vals.items()]


def main(argv=None):
    args = parse_args(argv)
    s = load_settings(args)
    # Use the exact tested API revision, not an unrelated editable checkout.
    import importlib.util
    spec = importlib.util.find_spec("verl")
    if spec is None or not spec.origin:
        raise RuntimeError("Install the pinned upstream verl environment; see verl_backend/README.md")
    source_root = Path(spec.origin).resolve().parent.parent
    if (source_root / ".git").exists():
        revision = subprocess.check_output(["git", "-C", str(source_root), "rev-parse", "HEAD"], text=True).strip()
        if revision != s["upstream_commit"]:
            raise RuntimeError("verl checkout does not match pinned revision: " + revision)
    overrides = {}
    if args.model:
        overrides[("paths", "model")] = args.model
    if args.train_file:
        overrides[("paths", "train_parquet")] = args.train_file
    cfg = runtime.load_config(args.grpo_config, overrides=overrides)
    if cfg["model"]["load_in_4bit"] or cfg["model"]["dtype"] != "bfloat16":
        raise ValueError("This profile is BF16 LoRA only")
    adapter = check_adapter(args.stage1_adapter, cfg["paths"]["model"], cfg["model"])
    if adapter:
        from train_maestro.policy.adapter_init import verify_stage1_alignment
        verify_stage1_alignment(adapter, cfg["paths"]["train_parquet"])
    if args.command == "stage2" and adapter is None:
        raise ValueError("Stage2 needs a completed SFT adapter; use grpo for base-only")
    if cfg["model"]["lora_dropout"] != 0:
        raise ValueError("This native FSDP LoRA profile requires zero dropout")
    if args.command == "grpo" and adapter is not None:
        raise ValueError("Pure GRPO must not load Stage1")
    if args.resume and args.command in ("check", "pilot"):
        raise ValueError("Resume the matching full run")
    root = Path(os.environ.get("RUN_ROOT") or "workspace/maestro").resolve()
    tag = ("sft" if adapter else "base") + ("-pilot" if args.command == "pilot" else "")
    output = Path(args.output_dir or root / "checkpoints" / ("stage2-verl-" + tag)).resolve()
    from transformers import AutoTokenizer
    from train_maestro.policy.verl_backend.dataset import prepare, write_prepared
    tokenizer = AutoTokenizer.from_pretrained(str(cfg["paths"]["model"]))
    runtime.verify_workproduct_audit(cfg["paths"]["train_parquet"])
    rows, refs, audits = prepare(cfg["paths"]["train_parquet"], tokenizer,
                                 cfg["rollout"]["max_prompt_tokens"],
                                 pilot_rows=32 if args.command == "pilot" else 0)
    batch = s["mini_batch_prompts"] * s["parameter_sync_step"]
    if len(rows["train"]) < batch:
        raise ValueError("Insufficient aligned training prompts")
    max_steps = args.max_steps or (2 if args.command == "pilot" else 0)
    judge = cfg["judge"]
    judge_kwargs = dict(registry_path=str(judge["registry"]), model=judge["model"],
                        api_key_env=judge["api_key_env"], workers=judge["workers"],
                        timeout=judge["timeout"], retries=judge["retries"])
    if not os.environ.get(judge["api_key_env"]):
        raise RuntimeError("Missing Judge API key: " + judge["api_key_env"])
    fingerprint = {
        "reward_rubric": RUBRIC_VERSION,
        "settings": s, "model": str(cfg["paths"]["model"]), "adapter": adapter,
        "adapter_sha256": hashlib.sha256((Path(adapter) / "adapter_model.safetensors").read_bytes()).hexdigest() if adapter else None,
        "data_sha256": hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
        "judge_context_sha256": hashlib.sha256(json.dumps(refs, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
        "judge": judge_kwargs, "max_steps": max_steps, "grpo_config": str(Path(args.grpo_config).resolve()),
        "grpo_config_sha256": hashlib.sha256(Path(args.grpo_config).read_bytes()).hexdigest(),
        "registry_sha256": hashlib.sha256(Path(judge["registry"]).read_bytes()).hexdigest(),
    }
    print("[MAESTRO/verl] " + json.dumps({"settings": s, "data": audits,
          "train_batch_prompts": batch, "save_sync_iterations": s["save_optimizer_steps"] // s["parameter_sync_step"],
          "output": str(output), "stage1_adapter": adapter}, ensure_ascii=False), flush=True)
    if args.command == "check":
        # Hydra composition only: no Ray/GPU or Judge API call.
        with tempfile.TemporaryDirectory() as tmp:
            prepared = Path(tmp)
            command = [sys.executable, "-m", "verl.trainer.main_ppo", *hydra_overrides(
                cfg, s, prepared, output, adapter, max_steps=max_steps), "--cfg", "job", "--resolve"]
            subprocess.run(command, cwd=ROOT, check=True)
        print("[MAESTRO/verl] Data, tokenizer and Hydra configuration preflight passed; no GPU/API test.")
        return
    import torch
    if torch.cuda.device_count() != s["trainer_gpus"] + s["rollout_gpus"]:
        raise ValueError("CUDA_VISIBLE_DEVICES must expose exactly the requested trainer + rollout GPUs")
    prepared = output / "prepared"
    manifest = output / "launch_manifest.json"
    if args.resume:
        if not manifest.is_file() or json.loads(manifest.read_text()) != fingerprint:
            raise ValueError("Resume requires the same model, data, Judge, adapter and training settings")
        if not (output / "checkpoints" / "latest_checkpointed_iteration.txt").is_file():
            raise FileNotFoundError("No committed native verl checkpoint")
        if not all((prepared / p).is_file() for p in ("train.parquet", "val.parquet", "judge_context.json")):
            raise FileNotFoundError("Resume requires the original prepared inputs")
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("Use a fresh output directory or --resume")
        output.mkdir(parents=True, exist_ok=True)
        write_prepared(prepared, rows, refs, judge_kwargs)
        manifest.write_text(json.dumps(fingerprint, indent=2, ensure_ascii=False))
    env = {**os.environ, "PYTHONPATH": str(ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
           "MAESTRO_VERL_JUDGE_CONTEXT": str(prepared / "judge_context.json"),
           "MAESTRO_VERL_OUTPUT": str(output), "MAESTRO_VERL_JUDGE_WORKERS": str(judge["workers"]),
           "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"}
    command = [sys.executable, "-m", "verl.trainer.main_ppo", *hydra_overrides(
        cfg, s, prepared, output, adapter, max_steps=max_steps, resume=args.resume)]
    subprocess.run(command, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
