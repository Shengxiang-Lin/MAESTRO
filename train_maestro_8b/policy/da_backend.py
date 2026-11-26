"""Stage 2 native DA-style GRPO backend: no Stage-1 Risk Head or RiskKV.

This is an independent Stage-2-owned implementation of the validated DA
training mechanics. No baseline/da-grpo source is imported:
- Unsloth FastLanguageModel BF16 LoRA + TRL external vLLM Server Mode
- Qwen3 Chat Template and TRL GRPOTrainer, DAPO + 0.01 KL
- Global Evidence & Recovery LLM Judge (default): graph+visible facts+recovery
- One maintained four-component environment-grounded reward.
Private decision states are loaded by the reward only, never by the policy.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


from train_maestro_8b.policy import grpo_runtime as runtime
from train_maestro_8b.policy.config_options import OPTIONS, resolve_cli

DEFAULT_CONFIG = runtime.DEFAULT_CONFIG


def build_stage2_config(args):
    cfg = resolve_cli(args)
    # Bind reward-only context to the SAME frozen unified-derived train data.
    private = cfg["paths"]["train_parquet"].parent / "private"
    for name, filename in (
        ("scenes_file", "scenes.jsonl"),
        ("claim_states", "claim_state_supervision.jsonl"),
        ("decision_states", "decision_reward_states.jsonl"),
    ):
        frozen = private / filename
        requested = getattr(args, name, None)
        if requested and Path(requested).expanduser().resolve() != frozen:
            raise ValueError(
                f"{name} must use prepared unified private evidence: {frozen}; "
                "do not mix an external Stage1/Stage4 file into Global Judge."
            )
        setattr(args, name, str(frozen))
    runtime.batch_plan(cfg)  # Validate global completions divisible by G.
    return cfg


def train_stage2(cfg: dict, *, resume: str | None, args):
    """Native Stage2 GRPO. Keep DA's trainer mechanics; replace only reward.

    Constructs and trains the policy with the environment-grounded Global Judge.
    """
    runtime.configure_runtime(cfg)
    print("[MAESTRO/Stage2] native DA GRPO; no Stage1 Risk Head/KV steering", flush=True)
    import torch
    topology = cfg["distributed"]
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    if world_size != topology["train_gpus"]:
        raise RuntimeError(
            f"Stage2 expects {topology['train_gpus']} training processes, "
            f"but WORLD_SIZE={world_size}; start via pipeline.sh pilot/grpo"
        )
    if not 0 <= local_rank < torch.cuda.device_count():
        raise RuntimeError("Stage2 LOCAL_RANK has no visible training GPU")
    torch.cuda.set_device(local_rank)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("Stage2 requires BF16-capable training GPUs")

    # Unsloth must patch before importing TRL, but standalone vLLM is
    # launched by a separate process on the rollout-only GPU.
    from unsloth import FastLanguageModel
    if topology["vllm_mode"] == "colocate":
        runtime.disable_vllm_flashinfer_autotune()
    from trl import GRPOConfig, GRPOTrainer
    from datasets import Dataset

    rows = runtime.load_dataset_rows(cfg["paths"]["train_parquet"])
    from train_maestro_8b.policy.trl_reward_adapter import (
        load_private_states, select_scorable_rows, prompt_lookup,
        make_stage2_reward_function,
    )
    private_states = load_private_states(args.decision_states)
    rows, selected_report = select_scorable_rows(rows, private_states)
    print("[MAESTRO/Stage2] state-aligned rows: " +
          json.dumps(selected_report, ensure_ascii=False), flush=True)
    if args.max_train_rows:
        if args.max_train_rows > len(rows):
            raise ValueError(
                f"pilot asks for {args.max_train_rows} scorable rows, "
                f"only {len(rows)} available"
            )
        rows = rows[:args.max_train_rows]
    if not rows:
        raise ValueError("Empty Stage2 training set")
    from train_maestro_8b.policy.global_judge_context import load_global_contexts
    global_contexts, audit = load_global_contexts(
        scenes_path=args.scenes_file, claim_states_path=args.claim_states,
        private_states=private_states, rows=rows,
    )
    print("[MAESTRO/Stage2] global evidence context: " +
          json.dumps(audit, ensure_ascii=False), flush=True)
    reward_function = make_stage2_reward_function(
        private_states=private_states, prompts=prompt_lookup(rows),
        judge=make_global_judge_instance(args, cfg),
        num_generations=cfg["rollout"]["num_generations"],
        diagnostics_path=runtime.ranked_path(cfg["paths"]["output_dir"] / "reward_diagnostics.jsonl"),
        global_contexts=global_contexts,
    )
    if rank == 0:
        print(f"[MAESTRO/Stage2] {len(rows)} reward-compatible Main decisions; "
              f"batch_plan={runtime.batch_plan(cfg)}", flush=True)
    model_cfg, rollout = cfg["model"], cfg["rollout"]
    model_kwargs = {
        "model_name": str(cfg["paths"]["model"]),
        "max_seq_length": model_cfg["max_seq_length"],
        "dtype": torch.bfloat16,
        "load_in_4bit": model_cfg["load_in_4bit"],
        "fast_inference": topology["vllm_mode"] == "colocate",
    }
    if topology["vllm_mode"] == "colocate":
        model_kwargs.update({
            "max_lora_rank": model_cfg["lora_rank"],
            "gpu_memory_utilization": rollout["gpu_memory_utilization"],
            "max_num_seqs": rollout["max_num_seqs"],
            "float8_kv_cache": False,
            "enforce_eager": rollout["enforce_eager"],
        })
    policy, tokenizer = FastLanguageModel.from_pretrained(**model_kwargs)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    # DA uses Qwen3 role/chat templates, not raw continuation+newline.
    runtime.check_prompt_lengths(rows, tokenizer, rollout["max_prompt_tokens"])
    policy = FastLanguageModel.get_peft_model(
        policy, r=model_cfg["lora_rank"], lora_alpha=model_cfg["lora_alpha"],
        lora_dropout=model_cfg["lora_dropout"],
        target_modules=model_cfg["lora_target_modules"],
        bias="none", use_gradient_checkpointing="unsloth",
        random_state=cfg["training"]["seed"],
    )
    stage1_warmstart = None
    if args.stage1_belief_adapter:
        from train_maestro_8b.policy.belief_init import load_stage1_belief_adapter
        stage1_warmstart = load_stage1_belief_adapter(
            policy, args.stage1_belief_adapter,
            stage2_model=args.model,
            rank=model_cfg["lora_rank"],
            alpha=model_cfg["lora_alpha"],
        )
        print("[MAESTRO/Stage2] Stage1 belief warm-start: " +
              json.dumps(stage1_warmstart, ensure_ascii=False), flush=True)
    training_config = GRPOConfig(**runtime.build_grpo_kwargs(cfg))
    trainer = GRPOTrainer(
        model=policy,
        processing_class=tokenizer,
        train_dataset=Dataset.from_list(rows),
        reward_funcs=[reward_function],
        args=training_config,
    )
    if not getattr(trainer, "use_vllm", False):
        raise RuntimeError("Stage2 DA vLLM rollout is not enabled")
    trainer.train(resume_from_checkpoint=resume)
    dest = cfg["paths"]["output_dir"] / "final_adapter"
    trainer.save_model(str(dest))
    if rank == 0:
        tokenizer.save_pretrained(str(dest))


def make_global_judge_instance(args, cfg):
    """Version-separated reward-only full graph / factual evidence Judge."""
    from train_maestro_8b.policy.global_judge import make_global_judge
    cache = args.judge_cache_jsonl or str(
        cfg["paths"]["output_dir"] / "global_judge_v7_cache.jsonl"
    )
    cache = str(runtime.ranked_path(cache))
    return make_global_judge(
        registry_path=cfg["judge"]["registry"],
        model=cfg["judge"]["model"],
        api_key_env=cfg["judge"]["api_key_env"],
        workers=cfg["judge"]["workers"],
        timeout=args.judge_timeout, retries=args.judge_retries,
        cache_path=cache,
    )


def verify_private_reward_data(args, cfg):
    from train_maestro_8b.policy.trl_reward_adapter import (
        load_private_states, select_scorable_rows,
    )
    states = load_private_states(args.decision_states)
    rows = runtime.load_dataset_rows(cfg["paths"]["train_parquet"])
    rows, summary = select_scorable_rows(rows, states)
    print("[MAESTRO/Stage2] private reward alignment: " +
          json.dumps(summary, ensure_ascii=False), flush=True)
    from train_maestro_8b.policy.global_judge_context import load_global_contexts
    _, audit = load_global_contexts(
        scenes_path=args.scenes_file, claim_states_path=args.claim_states,
        private_states=states, rows=rows,
    )
    print("[MAESTRO/Stage2] global preflight: " +
          json.dumps(audit, ensure_ascii=False), flush=True)


def run(args):
    cfg = build_stage2_config(args)
    if args.max_train_rows < 0:
        raise ValueError("Invalid pilot size")
    if args.judge_timeout <= 0 or args.judge_retries < 0:
        raise ValueError("Invalid semantic Judge timeout/retries")
    if args.dry_run:
        runtime.show_config(cfg)
        print("[MAESTRO/Stage2] reward=global-v7" +
              " decision_states=" + str(args.decision_states))
        return
    checks = runtime.environment_checks(cfg)
    if not args.test_judge:
        runtime.verify_prepared_global_context(cfg["paths"]["train_parquet"])
    if args.check:
        runtime.show_config(cfg)
        if not all(checks.values()):
            raise RuntimeError("Stage2 missing requirements: " + str(checks))
        verify_private_reward_data(args, cfg)
        return
    if not args.test_judge and not all(checks.values()):
        raise RuntimeError("Stage2 preflight failed: " + str(checks))
    if args.test_judge:
        judge = make_global_judge_instance(args, cfg)
        from train_maestro_8b.policy.global_judge import build_global_judge_prompt
        from train_maestro_8b.policy.global_judge_context import SCHEMA
        visible_prompt = build_global_judge_prompt(
            "User asks for project status. No reports have returned yet.", {
                "schema": SCHEMA, "decision_round": 1,
                "historical_assessment": {"completed_work": [], "observable_issues": [],
                                          "unlocalized_concerns": [], "shared_provenance": [], "revised_reports": []},
                "remaining_work": {"max_parallel_tasks": 2, "reference_can_complete": False,
                                   "goals": [{"task": "A", "status": "ready", "goal": "Verify project status"}],
                                   "source_contracts": {}},
                "reference_final_answer": [{"status": "Approved"}],
            })
        result = judge._request(
            visible_prompt,
            '{"action":"delegate_task","reasoning":"Find missing evidence",'
            '"params":{"tasks":[{"task_instruction":"Verify missing evidence",'
            '"model":"model_1","tools":["GoogleSearchAction"]}]}}',
        )
        print("[MAESTRO/Stage2] global-v7 Judge HTTP OK: " +
              json.dumps(result, ensure_ascii=False), flush=True)
        return
    if args.resume_from_checkpoint:
        from train_maestro_8b.policy.global_judge import RUBRIC_VERSION
        checkpoint = Path(args.resume_from_checkpoint).expanduser().resolve()
        for folder in (checkpoint, checkpoint.parent):
            manifest = folder / "stage2_da_training.json"
            if manifest.is_file() and json.loads(manifest.read_text(encoding="utf-8")).get("rubric_version") != RUBRIC_VERSION:
                raise ValueError("Cannot resume an optimizer trained with a different Judge rubric; start a fresh v7 run")
    print("[MAESTRO/Stage2] backend=Unsloth+TRL/vLLM; risk_head=off; "
          "reward=global-v7; formatter=Qwen3_chat_template", flush=True)
    train_stage2(
        cfg, resume=args.resume_from_checkpoint, args=args,
    )
    if int(os.environ.get("RANK", "0")) != 0:
        return
    destination = cfg["paths"]["output_dir"] / "stage2_da_training.json"
    destination.write_text(json.dumps({
        "schema": "maestro.stage2_da_training.v1",
        "trainer": "trl.GRPOTrainer",
        "rollout": "trl_vllm_" + cfg["distributed"]["vllm_mode"],
        "distributed": cfg["distributed"],
        "batch_plan": runtime.batch_plan(cfg),
        "stage1_risk_head": False,
        "riskkv": False,
        "stage1_belief_adapter": str(args.stage1_belief_adapter) if args.stage1_belief_adapter else None,
        "reward": "global",
        "rubric_version": "maestro.global_evidence_orchestration_judge.v7",
        "reward_formula": "0.10*format+0.15*task_tool+0.35*evidence_awareness+0.40*global_orchestration",
        "decision_states": str(args.decision_states),
        "global_scene_file": str(args.scenes_file),
        "global_claim_states": str(args.claim_states),
        "data_source": str(cfg["paths"]["train_parquet"]),
        "num_generations": cfg["rollout"]["num_generations"],
        "max_prompt_tokens": cfg["rollout"]["max_prompt_tokens"],
        "max_completion_tokens": cfg["rollout"]["max_completion_tokens"],
    }, indent=2), encoding="utf-8")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--model", default=None)
    p.add_argument("--train_file", default=None)
    p.add_argument("--output_dir", default=None)
    for dest, _, _, _, converter in OPTIONS:
        p.add_argument("--" + dest, type=converter, default=None,
                       help="Override the value in grpo_config.yaml")
    p.add_argument("--max_train_rows", type=int, default=0)
    p.add_argument("--stage1_belief_adapter", default=None,
                   help="Optional Stage1 PEFT adapter directory; loads weights into the existing LoRA")
    p.add_argument("--scenes_file", default=None,
                   help="Prepared private Scene path, inferred from train_file")
    p.add_argument("--claim_states", default=None,
                   help="Prepared claim snapshot path, inferred from train_file")
    p.add_argument("--decision_states", default=None,
                   help="Local private pre-action state sidecar, never sent to policy/Judge")
    p.add_argument("--judge_cache_jsonl", default=None)
    p.add_argument("--check", action="store_true")
    p.add_argument("--test_judge", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--resume_from_checkpoint")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
