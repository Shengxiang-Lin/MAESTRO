"""Stage 1: joint evidence reasoning and orchestration action SFT."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import random
import torch
from torch.utils.data import Dataset
from torch.utils.checkpoint import checkpoint

from .data import SCHEMA, verify_dataset
from .continuation import tokenize_response
from .objectives import sequence_span_scores
from .token_cache import load_or_build
from .checkpoints import (publish_checkpoint, resume_signature, select_resume,
                          verify_resume, write_manifest)
from .config import load_config as load_evidence_config
from environment.persistence import write_json_atomic

from train_maestro.policy import grpo_runtime as runtime

def safe_attention_context(attention_backend: str):
    """Fail closed instead of using quadratic-memory math SDPA at long length."""
    if attention_backend != "sdpa":
        return nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel
    return sdpa_kernel([SDPBackend.FLASH_ATTENTION,
                        SDPBackend.EFFICIENT_ATTENTION])


def check_checkpointing(backbone):
    """Verify checkpointing on the decoder ACTUALLY called by Stage1."""
    enabled = [
        module for module in backbone.modules()
        if getattr(module, "gradient_checkpointing", False)
    ]
    if not enabled:
        raise RuntimeError(
            "No gradient-checkpointed decoder modules found in "
            "the live LoRA backbone. Long-context training would OOM."
        )
    return len(enabled)


def make_lora_backbone(model_name: str, *, load_in_4bit: bool,
                       rank: int, alpha: int, max_length: int, target_modules: list[str],
                       attention_backend: str = "sdpa", seed: int = 17):
    """Use the same Unsloth loader/LoRA projections as Stage2."""
    from unsloth import FastLanguageModel
    if load_in_4bit:
        from importlib.metadata import PackageNotFoundError, version
        from packaging.version import Version
        try:
            available = Version(version("bitsandbytes")) >= Version("0.46.1")
        except PackageNotFoundError:
            available = False
        if not available:
            raise RuntimeError("4-bit Stage1 requires bitsandbytes>=0.46.1; use BF16 or install it")
    policy, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name, max_seq_length=max_length,
        dtype=torch.bfloat16, load_in_4bit=load_in_4bit,
        fast_inference=False, attn_implementation=attention_backend,
    )
    policy = FastLanguageModel.get_peft_model(
        policy, r=rank, lora_alpha=alpha, lora_dropout=0.,
        target_modules=target_modules, bias="none",
        # Response activations are recomputed; avoid unverified offload buffers.
        use_gradient_checkpointing=True, random_state=seed,
    )
    FastLanguageModel.for_training(policy, use_gradient_checkpointing=True)
    policy.config.use_cache = False
    backbone = policy.get_base_model().model
    count = check_checkpointing(backbone)
    print(f"[MAESTRO/Stage1] Unsloth decoder checkpointing: {count} modules",
          flush=True)
    return policy, tokenizer



# New objective requires a new native checkpoint identity.
CHECKPOINT_SCHEMA = "maestro.stage1_orchestration_sft_checkpoint.v1"


def text_tokenizer(processor_or_tokenizer):
    """Use the text interface, including multimodal Unsloth loaders."""
    tokenizer = getattr(processor_or_tokenizer, "tokenizer", processor_or_tokenizer)
    if tokenizer is not processor_or_tokenizer:
        # A processor can own the native template instead of its text tokenizer.
        template = getattr(processor_or_tokenizer, "chat_template", None)
        if template:
            tokenizer.chat_template = template
    return tokenizer


def tokenize_rows(lines, tokenizer, *, split, mapping):
    seen = set()
    for line in lines:
        row = json.loads(line)
        if row.get("schema") != SCHEMA or row["decision_id"] in seen or mapping.get(row["scene_id"]) != split:
            raise ValueError("invalid_or_cross_split_sft_row")
        seen.add(row["decision_id"])
        yield tokenize_response(tokenizer, row)


class OrchestrationDataset(Dataset):
    """Each independently reviewed Decision is trained exactly once per epoch."""
    def __init__(self, path, tokenizer, max_length, *, split, mapping, cache_dir=None,
                 skip_overlong=False):
        self.rows, self.cache_hit = load_or_build(
            path, tokenizer=tokenizer, schema=SCHEMA, split=split, mapping=mapping,
            directory=cache_dir,
            build=lambda lines: tokenize_rows(lines, tokenizer, split=split, mapping=mapping))
        self.original_count = len(self.rows)
        self.max_length = max_length
        self.skip_overlong = skip_overlong
        self.before_coverage = self.coverage(self.rows)
        self.excluded = [
            {**{k: r[k] for k in ("decision_id", "source", "scenario", "state_type", "action_type")},
             "tokens": len(r["ids"])}
            for r in self.rows if len(r["ids"]) > max_length
        ]
        if self.excluded and not skip_overlong:
            examples = [(r["decision_id"], r["tokens"]) for r in self.excluded[:5]]
            raise ValueError(f"empty or overlong SFT {split}: {len(self.excluded)} examples={examples}; no silent truncation")
        if skip_overlong:
            self.rows = [r for r in self.rows if len(r["ids"]) <= max_length]
        if not self.rows:
            raise ValueError(f"empty SFT {split} after length filtering: {self.original_count} input samples")
        print(f"[MAESTRO/Stage1] Length filter {split}: {self.original_count} -> {len(self.rows)}"
              f" | skipped={len(self.excluded)} | max_length={max_length}", flush=True)

    @staticmethod
    def coverage(rows):
        coverage = {key: dict(sorted(Counter(r[key] for r in rows).items()))
                    for key in ("source", "scenario", "state_type", "action_type")}
        coverage["lifecycle_stratum"] = dict(sorted(Counter(
            "/".join(r[k] for k in ("source", "state_type", "action_type", "scenario"))
            for r in rows).items()))
        return coverage

    def selection(self):
        # Ordered IDs bind the effective training/evaluation sequence, not only its size.
        selected = [r["decision_id"] for r in self.rows]
        after = self.coverage(self.rows)
        return {
            "original_samples": self.original_count, "retained_samples": len(self.rows),
            "skipped_samples": len(self.excluded),
            "skipped_fraction": len(self.excluded) / self.original_count,
            "selected_ids_sha256": hashlib.sha256(json.dumps(selected, ensure_ascii=False,
                separators=(",", ":")).encode()).hexdigest(),
            "coverage_before": self.before_coverage, "coverage_after": after,
            "missing_groups": {k: sorted(set(self.before_coverage[k]) - set(after[k]))
                               for k in after},
            "excluded": self.excluded,
        }

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]

    def statistics(self):
        lengths = sorted(len(r["ids"]) for r in self.rows)
        return {"samples": len(self), "max_tokens": lengths[-1],
                "p95_tokens": lengths[math.ceil(.95*len(lengths))-1],
                "p50_tokens": lengths[math.ceil(.50*len(lengths))-1],
                "prompt_tokens": sum(r["start"] for r in self.rows),
                "reasoning_tokens": sum(r["boundary"]-r["start"] for r in self.rows),
                "action_tokens": sum(len(r["ids"])-r["boundary"] for r in self.rows),
                "cache_hit": self.cache_hit}


def collate(items):
    return {"sft_items": items}


def compute_example_loss(model, item, *, attention_backend="sdpa", reasoning_weight=1., action_weight=1.):
    base = model.get_base_model()
    backbone, head = base.model, base.lm_head
    ids = torch.tensor(item["ids"], dtype=torch.long, device=next(backbone.parameters()).device)
    spans = [(item["start"], item["boundary"]), (item["boundary"], len(ids))]
    def run(ids):
        return sequence_span_scores(backbone, head, ids, spans,
            attention_context=lambda: safe_attention_context(attention_backend))
    scores = checkpoint(run, ids, use_reentrant=False) if torch.is_grad_enabled() else run(ids)
    reasoning, action = -scores
    return reasoning_weight*reasoning + action_weight*action, reasoning, action


def evaluate(model, dataset, **kwargs):
    from tqdm.auto import tqdm
    was_training = model.training
    model.eval()
    groups = defaultdict(lambda: defaultdict(float))
    try:
        with torch.no_grad():
            for item in tqdm(dataset, desc="Orchestration SFT validation", unit="row"):
                loss, reasoning, action = compute_example_loss(model, item, **kwargs)
                for key in ("all", "source/" + item["source"], "state/" + item["state_type"],
                            "scenario/" + item["scenario"], "action/" + item["action_type"]):
                    acc = groups[key]
                    acc["rows"] += 1
                    acc["loss"] += float(loss)
                    acc["reasoning_nll"] += float(reasoning)
                    acc["action_nll"] += float(action)
        def finish(acc):
            n = int(acc["rows"])
            return {"rows": n, **{k:v/n for k,v in acc.items() if k != "rows"}}
        return {**finish(groups["all"]), "by_group": {k:finish(v) for k,v in sorted(groups.items()) if k != "all"}}
    finally:
        model.train(was_training)


def resolve_model_config(args):
    """Use the same base and LoRA projection configuration as Stage2."""
    overrides = {}
    for attr, section, key in (("model", "paths", "model"),
                               ("lora_rank", "model", "lora_rank"),
                               ("lora_alpha", "model", "lora_alpha")):
        value = getattr(args, attr, None)
        if value is not None:
            overrides[(section, key)] = value
    cfg = runtime.load_config(args.config, overrides=overrides)
    args.model = str(cfg["paths"]["model"])
    args.lora_rank = cfg["model"]["lora_rank"]
    args.lora_alpha = cfg["model"]["lora_alpha"]
    args.lora_target_modules = list(cfg["model"]["lora_target_modules"])
    return args


def main(argv=None):
    defaults = load_evidence_config()["training"]
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(runtime.DEFAULT_CONFIG))
    p.add_argument("--model", default=None, help="Override base model in shared config")
    p.add_argument("--train_file", required=True)
    p.add_argument("--val_file", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--max_length", type=int, default=defaults["max_length"])
    length_policy = p.add_mutually_exclusive_group()
    length_policy.add_argument("--skip_overlong", action="store_true", default=defaults["skip_overlong"],
                               help="Exclude whole overlong examples in every split; never truncate")
    length_policy.add_argument("--no_skip_overlong", dest="skip_overlong", action="store_false")
    p.add_argument("--attention_backend", choices=["sdpa", "flash_attention_2"], default=defaults["attention_backend"])
    p.add_argument("--epochs", type=int, default=defaults["epochs"])
    p.add_argument("--max_steps", type=int, default=defaults["max_steps"])
    p.add_argument("--save_steps", type=int, default=defaults["save_steps"], help="Optimizer steps between native checkpoints")
    p.add_argument("--save_total_limit", type=int, default=defaults["save_total_limit"], help="Keep the latest N native checkpoints")
    p.add_argument("--resume_from_checkpoint", default=None, help="latest or explicit newest checkpoint path in output_dir")
    p.add_argument("--grad_accum", type=int, default=defaults["grad_accum"])
    p.add_argument("--batch_size", type=int, default=defaults["batch_size"])
    p.add_argument("--lr", type=float, default=defaults["lr"])
    p.add_argument("--lora_rank", type=int, default=None)
    p.add_argument("--lora_alpha", type=int, default=None)
    p.add_argument("--reasoning_weight", type=float, default=defaults["reasoning_weight"])
    p.add_argument("--action_weight", type=float, default=defaults["action_weight"])
    precision = p.add_mutually_exclusive_group()
    precision.add_argument("--bf16_full", action="store_true", default=defaults["bf16_full"])
    precision.add_argument("--load_in_4bit", dest="bf16_full", action="store_false")
    p.add_argument("--seed", type=int, default=defaults["seed"])
    p.add_argument("--check_only", action="store_true", help="Validate tokenization and data without loading weights")
    args = p.parse_args(argv)
    resolve_model_config(args)
    if min(args.epochs, args.grad_accum, args.max_length, args.lora_rank, args.lora_alpha, args.batch_size, args.save_steps, args.save_total_limit) < 1 or args.max_steps == 0 or args.lr <= 0 or any(not math.isfinite(w) or w < 0 for w in (args.reasoning_weight, args.action_weight)) or args.reasoning_weight + args.action_weight <= 0:
        raise ValueError("invalid SFT training configuration")
    output = Path(args.output_dir).expanduser().resolve()
    resume = None if args.check_only else select_resume(output, args.resume_from_checkpoint)
    if args.check_only:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    else:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or torch.cuda.device_count() != 1 or int(os.environ.get("WORLD_SIZE", "1")) != 1:
            raise RuntimeError("SFT Stage1 requires exactly one visible BF16-capable CUDA GPU")
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        policy, tokenizer = make_lora_backbone(
            args.model, load_in_4bit=not args.bf16_full, rank=args.lora_rank,
            alpha=args.lora_alpha, max_length=args.max_length,
            target_modules=args.lora_target_modules,
            attention_backend=args.attention_backend, seed=args.seed)
    tokenizer = text_tokenizer(tokenizer)
    data_root = Path(args.train_file).resolve().parent
    if Path(args.val_file).resolve().parent != data_root:
        raise ValueError("Stage1 train/val must share one exported data directory")
    metadata = verify_dataset(data_root)
    schema = metadata["schema"]
    if Path(args.train_file).resolve() != data_root / "train.jsonl" or Path(args.val_file).resolve() != data_root / "val.jsonl":
        raise ValueError("Stage1 requires canonical train/val files")
    mapping = json.loads((data_root / "splits.json").read_text())["scene_to_split"]
    cache_dir = data_root / "token_cache"
    datasets = {split: OrchestrationDataset(data_root / (split + ".jsonl"), tokenizer,
                  args.max_length, split=split, mapping=mapping, cache_dir=cache_dir,
                  skip_overlong=args.skip_overlong)
                for split in ("train", "val", "test")}
    train, val = datasets["train"], datasets["val"]
    if any(ds.original_count != metadata["counts"][split] for split, ds in datasets.items()):
        raise ValueError("SFT source sample count mismatch")
    selection = {"max_length": args.max_length, "skip_overlong": args.skip_overlong,
                 "splits": {k: v.selection() for k, v in datasets.items()}}
    selection_digest = hashlib.sha256(json.dumps(selection, sort_keys=True,
        ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    report = cache_dir / f"length_filter-{selection_digest}.json"
    cache_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(report, selection, trailing_newline=True)
    for split, info in selection["splits"].items():
        missing = {k: v for k, v in info["missing_groups"].items() if v}
        if missing:
            print(f"[MAESTRO/Stage1] WARNING {split} lost coverage groups: {missing}", flush=True)
    print(json.dumps({"datasets": {k:v.statistics() for k,v in datasets.items()},
                      "length_filter": {"report": str(report), "sha256": selection_digest,
                          "splits": {k: {n: v for n, v in info.items() if n != "excluded"}
                                     for k, info in selection["splits"].items()}},
                      "weights": {"reasoning": args.reasoning_weight, "action": args.action_weight}}), flush=True)
    if args.check_only:
        print("Joint reasoning/action SFT data/tokenizer preflight passed", flush=True)
        return
    from transformers import TrainingArguments, Trainer, TrainerCallback
    params = [v for k,v in policy.named_parameters() if v.requires_grad]
    if not params or any("lora_" not in k for k,v in policy.named_parameters() if v.requires_grad):
        raise RuntimeError("only LoRA may be trainable")
    if any(p.requires_grad for p in policy.get_base_model().lm_head.parameters()):
        raise RuntimeError("original LM head must be frozen")
    kw = {"attention_backend": args.attention_backend,
          "reasoning_weight": args.reasoning_weight, "action_weight": args.action_weight}
    total = math.ceil(math.ceil(len(train)/args.batch_size)/args.grad_accum)*args.epochs
    if args.max_steps > 0:
        total = min(total, args.max_steps)
    output.mkdir(parents=True, exist_ok=True)
    signature = resume_signature(args, tokenizer, total, selection_digest=selection_digest)
    validation = verify_resume(resume, signature)

    def checkpoint_manifest(step, kind):
        return {"schema": CHECKPOINT_SCHEMA, "data_schema": schema,
                    "base_model": str(Path(args.model).resolve()), "lora_rank": args.lora_rank,
                    "lora_alpha": args.lora_alpha, "lora_target_modules": args.lora_target_modules,
                    "steps": step, "validation": validation, "config": vars(args),
                    "train_samples": len(train), "val_samples": len(val),
                    "length_filter": selection, "length_filter_sha256": selection_digest,
                    "objective": "joint_reasoning_action_sft",
                    "unified_manifest_sha256": metadata["manifest_sha256"],
                    "target_type": metadata["target_type"],
                    "split_sha256": metadata["file_sha256"]["splits.json"], "kind": kind,
                    "resume_signature": signature}

    class SaveCheckpoint(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            # Also keep the final optimizer step when it is off cadence.
            if state.global_step == state.max_steps:
                control.should_save = True
            return control

        def on_save(self, args, state, control, **kwargs):
            directory = output / f"checkpoint-{state.global_step}"
            publish_checkpoint(directory, checkpoint_manifest(state.global_step, "trainer_checkpoint"))
            print(f"[MAESTRO/Stage1] Saved resumable checkpoint: {directory}", flush=True)
            return control

    class CheckGradient(TrainerCallback):
        checked = False
        def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
            if not self.checked:
                grads = [p.grad for n,p in model.named_parameters() if "lora_" in n and p.requires_grad and p.grad is not None]
                if not grads or not all(torch.isfinite(g).all() for g in grads) or not any(g.detach().abs().sum() > 0 for g in grads):
                    raise RuntimeError("SFT failed to produce finite nonzero LoRA gradients")
                self.checked = True
            return control

    class OrchestrationTrainer(Trainer):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.model_accepts_loss_kwargs = False
            self.components = defaultdict(float)
            self.component_count = 0

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            results = [compute_example_loss(model, item, **kw) for item in inputs["sft_items"]]
            loss = torch.stack([x[0] for x in results]).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite SFT loss")
            if model.training:
                self.component_count += len(results)
                for x in results:
                    self.components["reasoning_nll"] += float(x[1].detach())
                    self.components["action_nll"] += float(x[2].detach())
            return (loss, {"loss": loss}) if return_outputs else loss

        def log(self, logs, *args, **kwargs):
            if "loss" in logs and self.component_count:
                logs = {**logs, **{k:v/self.component_count for k,v in self.components.items()}}
                self.components.clear()
                self.component_count = 0
            return super().log(logs, *args, **kwargs)

        def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
            with self.accelerator.autocast():
                score = evaluate(self.model, self.eval_dataset if eval_dataset is None else eval_dataset, **kw)
            validation.append({"epoch": self.state.epoch, "step": self.state.global_step, **score})
            metrics = {f"{metric_key_prefix}_{k}":v for k,v in score.items() if isinstance(v,(int,float))}
            self.log(metrics)
            self.control = self.callback_handler.on_evaluate(self.args, self.state, self.control, metrics)
            return metrics

    training_args = TrainingArguments(
        output_dir=str(output), per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1, gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs, max_steps=total, learning_rate=args.lr,
        lr_scheduler_type="linear", warmup_steps=int(.03*total), max_grad_norm=1.,
        weight_decay=.01, bf16=True, fp16=False, gradient_checkpointing=False,
        remove_unused_columns=False, label_names=[], logging_steps=10, logging_first_step=True,
        eval_strategy="epoch", save_strategy="steps", save_steps=args.save_steps,
        save_total_limit=args.save_total_limit, save_only_model=False,
        load_best_model_at_end=False, report_to="none",
        seed=args.seed, data_seed=args.seed, dataloader_num_workers=0)
    trainer = OrchestrationTrainer(model=policy, args=training_args, train_dataset=train,
                         eval_dataset=val, data_collator=collate, processing_class=tokenizer,
                         optimizers=(torch.optim.AdamW(params, lr=args.lr, weight_decay=.01), None),
                         callbacks=[CheckGradient(), SaveCheckpoint()])
    trainer.train(resume_from_checkpoint=str(resume[0]) if resume else None)
    step = trainer.state.global_step
    if not validation or validation[-1]["step"] != step:
        trainer.evaluate()
    policy.save_pretrained(str(output / "adapter"))
    tokenizer.save_pretrained(str(output / "adapter"))
    write_manifest(output, checkpoint_manifest(step, "final_adapter"))


if __name__ == "__main__":
    main()
