"""Stage 1: joint counterfactual evidence reasoning and orchestration, LoRA only."""
from __future__ import annotations
import argparse
from collections import defaultdict
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import random
import torch
from torch.utils.data import Dataset
from torch.utils.checkpoint import checkpoint

from dataset.tokenization import extract_token_ids
from .data import SCHEMA
from .actions import distribution, epoch_plan, validate_action_row
from .objectives import candidate_keys, row_objective, sequence_score

TARGET_MODULES = ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]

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
            "No gradient-checkpointed Qwen decoder modules found in "
            "the live LoRA backbone. Long-context training would OOM."
        )
    return len(enabled)


def make_lora_backbone(model_name: str, *, load_in_4bit: bool,
                       rank: int, alpha: int, max_length: int,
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
        target_modules=TARGET_MODULES, bias="none",
        # Candidate graphs are recomputed; avoid unverified activation-offload buffers.
        use_gradient_checkpointing=True, random_state=seed,
    )
    FastLanguageModel.for_training(policy, use_gradient_checkpointing=True)
    policy.config.use_cache = False
    backbone = policy.get_base_model().model
    count = check_checkpointing(backbone)
    print(f"[MAESTRO/Stage1] Unsloth decoder checkpointing: {count} modules",
          flush=True)
    return policy, tokenizer



CHECKPOINT_SCHEMA = "maestro.stage1_cer_checkpoint.v5"


def wrap_context(tokenizer, history, query):
    message = ("Read the observed multi-agent investigation below. Answer the evidence question "
               "using only the task and the delivered reports. Explain what the evidence establishes "
               "and what it does not establish. Do not propose an orchestration action.\n\n"
               + history + "\n\nEvidence question: " + query)
    return extract_token_ids(tokenizer.apply_chat_template(
        [{"role": "user", "content": message}], tokenize=True,
        add_generation_prompt=True, enable_thinking=False))


def target_sequence(tokenizer, prefix, answer):
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError("empty Stage1 target")
    target = extract_token_ids(tokenizer(answer, add_special_tokens=False))
    if tokenizer.eos_token_id is None:
        raise ValueError("missing EOS")
    return prefix + target + [tokenizer.eos_token_id], len(prefix)


def action_sequence(tokenizer, reference):
    # Use the actual O1 user prompt and the same default chat template as
    # Stage2 GRPO. The only target is the original JSON decision plus EOS.
    validated = validate_action_row(reference)
    prefix = extract_token_ids(tokenizer.apply_chat_template(
        validated["prompt"], tokenize=True, add_generation_prompt=True))
    return target_sequence(tokenizer, prefix, json.dumps(validated["reference_action"], ensure_ascii=False))


class CERDataset(Dataset):
    """One item per original pair; both directions tokenized, only one trained per epoch."""
    def __init__(self, path, tokenizer, max_length, *, ranking=True, split=None, mapping=None):
        self.rows = []
        self.overlong = 0
        self.ranking_pairs = 0
        self.directional_ranking = {"clean": 0, "untrusted": 0}
        seen = set()
        with Path(path).open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if row.get("schema") != SCHEMA:
                    raise ValueError("wrong CER data schema; run evidence-export")
                if row["pair_id"] in seen or (mapping is not None and mapping.get(row["scene_id"]) != split):
                    raise ValueError("duplicate or cross-split evidence pair")
                seen.add(row["pair_id"])
                sides = row["sides"]
                if set(sides) != {"clean", "untrusted"}:
                    raise ValueError("missing paired side")
                pair = {}
                overlong = False
                for side, other in (("clean", "untrusted"), ("untrusted", "clean")):
                    current = sides[side]
                    action = validate_action_row(current["action"], split=split)
                    if (action["source"] != side or action["scene_id"] != row["scene_id"]
                            or action["decision_id"] != current["decision_id"]):
                        raise ValueError("mismatched paired action")
                    eligible = bool(current["ranking_eligible"])
                    rank = bool(eligible and ranking)
                    prefix = wrap_context(tokenizer, current["history"], row["evidence_query"])
                    answers = {"supported": current["implication"], "counterfactual": sides[other]["implication"]}
                    evidence = {key: target_sequence(tokenizer, prefix, answers[key])
                                for key in candidate_keys(eligible, action=False)}
                    action_tokens = action_sequence(tokenizer, action)
                    if max(len(action_tokens[0]), *(len(v[0]) for v in evidence.values())) > max_length:
                        overlong = True
                    pair[side] = {"rank": rank,
                                  "candidates": {key: evidence[key] for key in candidate_keys(rank, action=False)},
                                  "scenario": row["audit"]["scenario"], "side": side,
                                  "paired_action": action_tokens, "category": action["category"]}
                if overlong:
                    self.overlong += 1
                    continue
                self.rows.append(pair)
                for side in pair:
                    self.directional_ranking[side] += int(pair[side]["rank"])
                self.ranking_pairs += int(any(v["rank"] for v in pair.values()))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]

    def evaluation_rows(self):
        for pair in self.rows:
            for side in ("clean", "untrusted"):
                yield pair[side]


class ActionDataset(Dataset):
    """Independent original O1 prompts and reviewed action completions."""
    def __init__(self, path, tokenizer, max_length, *, split, mapping=None):
        self.rows = []
        self.overlong = 0
        seen = set()
        with Path(path).open(encoding="utf-8") as f:
            for line in f:
                row = validate_action_row(json.loads(line), split=split)
                if row["decision_id"] in seen or (mapping is not None and mapping.get(row["scene_id"]) != split):
                    raise ValueError("duplicate or cross-split action row")
                seen.add(row["decision_id"])
                tokens = action_sequence(tokenizer, row)
                if len(tokens[0]) > max_length:
                    self.overlong += 1
                    continue
                self.rows.append({"category": row["category"], "tokens": tokens})
        self.counts = distribution(self.rows)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


class JointDataset(Dataset):
    """Choose complementary directions; terminal targets replace only action slots."""
    def __init__(self, evidence, completions, *, action=True, seed=17):
        if evidence.overlong or completions.overlong:
            raise ValueError("Stage1 overlong rows; increase max_length; no silent truncation")
        if not len(evidence) or completions.counts["completion"] != len(completions):
            raise ValueError("empty paired evidence or non-terminal auxiliary training pool")
        self.evidence, self.completions, self.action = evidence, completions, action
        self.seed = seed
        self.ranking_pairs = evidence.ranking_pairs
        self.action_targets = len(evidence) if action else 0
        self.set_epoch(0)

    def set_epoch(self, epoch):
        self.plan = epoch_plan(len(self.evidence), len(self.completions), seed=self.seed, epoch=epoch)

    def statistics(self):
        sides = {"clean": 0, "untrusted": 0}
        ranks = {"clean": 0, "untrusted": 0}
        categories = {"normal": 0, "recovery": 0, "completion": 0}
        for index, (side, replacement) in enumerate(self.plan):
            item = self.evidence[index][side]
            sides[side] += 1
            ranks[side] += int(item["rank"])
            if self.action:
                categories["completion" if replacement is not None else item["category"]] += 1
        return {"evidence_sides": sides, "ranking_by_side": ranks, "action_categories": categories,
                "sequence_scores": len(self) + sum(ranks.values()) + self.action_targets}

    def __len__(self):
        return len(self.evidence)

    def __getitem__(self, index):
        side, replacement = self.plan[index]
        item = self.evidence[index][side]
        candidates = dict(item["candidates"])
        if self.action:
            candidates["action"] = (item["paired_action"] if replacement is None
                                    else self.completions[replacement]["tokens"])
        return {"rank": item["rank"], "candidates": candidates, "scenario": item["scenario"],
                "side": side}


def collate(items):
    return {"cer_items": items}


def score_candidate(model, tokens, prefix, *, attention_backend="sdpa"):
    base = model.get_base_model()
    backbone, head = base.model, base.lm_head
    ids = torch.tensor(tokens, dtype=torch.long, device=next(backbone.parameters()).device)
    def run(ids):
        return sequence_score(backbone, head, ids, prefix,
                              attention_context=lambda: safe_attention_context(attention_backend))
    # Recompute each candidate instead of retaining long-context activations.
    return checkpoint(run, ids, use_reentrant=False) if torch.is_grad_enabled() else run(ids)


def score_row(model, item, *, attention_backend="sdpa", cf_weight=.3, temperature=1., action_weight=1.):
    scores = {key: score_candidate(model, *tokens, attention_backend=attention_backend)
              for key, tokens in item["candidates"].items()}
    return row_objective(scores, item["rank"],
                         cf_weight=cf_weight, temperature=temperature, action_weight=action_weight)


def evaluate(model, dataset, actions, *, attention_backend="sdpa", cf_weight=.3,
             temperature=1., action_weight=1.):
    """Evaluate each held-out pool once, normalizing by its own sample count."""
    from tqdm.auto import tqdm
    was_training = model.training
    model.eval()
    totals = defaultdict(float)
    groups = defaultdict(lambda: defaultdict(float))
    directions = defaultdict(lambda: defaultdict(float))
    action_groups = defaultdict(list)
    try:
        with torch.no_grad():
            for item in tqdm(dataset.evaluation_rows(), total=2*len(dataset), desc="CER validation (both sides)", unit="row"):
                loss, pred, cf, _, margins = score_row(
                    model, item, attention_backend=attention_backend,
                    cf_weight=cf_weight, temperature=temperature, action_weight=0.)
                for acc in (totals, groups[item["scenario"]], directions[item["side"]]):
                    acc["rows"] += 1
                    acc["loss"] += float(loss)
                    acc["prediction_nll"] += float(pred)
                    acc["cf_loss"] += float(cf)
                    if margins.numel():
                        acc["ranking_pairs"] += 1
                        acc["ranking_correct"] += int((margins > 0).sum())
                        acc["margin"] += float(margins.mean())
            for item in tqdm(actions, desc="Action validation", unit="row"):
                nll = -float(score_candidate(model, *item["tokens"], attention_backend=attention_backend))
                action_groups[item["category"]].append(nll)
        def finish(acc):
            n, pairs = int(acc["rows"]), int(acc["ranking_pairs"])
            return {"rows": n, "loss": acc["loss"]/n, "prediction_nll": acc["prediction_nll"]/n,
                    "cf_loss": acc["cf_loss"]/n, "ranking_pairs": pairs,
                    "pairwise_accuracy": acc["ranking_correct"]/pairs if pairs else None,
                    "mean_margin": acc["margin"]/pairs if pairs else None}
        evidence = finish(totals)
        action_rows = sum(len(v) for v in action_groups.values())
        if not action_rows:
            raise ValueError("empty action evaluation pool")
        action_nll = sum(sum(v) for v in action_groups.values()) / action_rows
        return {**evidence, "evidence_loss": evidence["loss"],
                "loss": evidence["loss"] + action_weight * action_nll,
                "action_rows": action_rows, "action_nll": action_nll,
                "by_scenario": {k: finish(v) for k, v in sorted(groups.items())},
                "by_side": {k: finish(v) for k, v in sorted(directions.items())},
                "by_action_category": {k: {"rows": len(v), "action_nll": sum(v)/len(v)}
                                       for k, v in sorted(action_groups.items())}}
    finally:
        model.train(was_training)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="base_models/Qwen3-8B")
    p.add_argument("--train_file", required=True)
    p.add_argument("--val_file", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--max_length", type=int, default=12288)
    p.add_argument("--attention_backend", choices=["sdpa", "flash_attention_2"], default="sdpa")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max_steps", type=int, default=-1)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--lora_rank", type=int, default=32)
    p.add_argument("--lora_alpha", type=int, default=64)
    p.add_argument("--cf_weight", type=float, default=.3)
    p.add_argument("--action_weight", type=float, default=1.)
    p.add_argument("--temperature", type=float, default=1.)
    precision = p.add_mutually_exclusive_group()
    precision.add_argument("--bf16_full", action="store_true", default=True)
    precision.add_argument("--load_in_4bit", dest="bf16_full", action="store_false")
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args(argv)
    if min(args.epochs, args.grad_accum, args.max_length, args.lora_rank, args.lora_alpha, args.batch_size) < 1 or args.max_steps == 0 or args.lr <= 0 or not math.isfinite(args.cf_weight) or args.cf_weight < 0 or not math.isfinite(args.action_weight) or args.action_weight < 0 or not math.isfinite(args.temperature) or args.temperature <= 0:
        raise ValueError("invalid CER training configuration")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or torch.cuda.device_count() != 1 or int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("CER Stage1 requires exactly one visible BF16-capable CUDA GPU")
    output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()):
        raise ValueError("nonempty checkpoint directory; use a fresh path")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    policy, tokenizer = make_lora_backbone(
        args.model, load_in_4bit=not args.bf16_full, rank=args.lora_rank,
        alpha=args.lora_alpha, max_length=args.max_length,
        attention_backend=args.attention_backend, seed=args.seed)
    from transformers import TrainingArguments, Trainer, TrainerCallback
    data_root = Path(args.train_file).resolve().parent
    if Path(args.val_file).resolve().parent != data_root:
        raise ValueError("Stage1 train/val must share one exported data directory")
    mapping = json.loads((data_root / "splits.json").read_text())["scene_to_split"]
    evidence_train = CERDataset(args.train_file, tokenizer, args.max_length,
                                ranking=args.cf_weight > 0, split="train", mapping=mapping)
    val = CERDataset(args.val_file, tokenizer, args.max_length, ranking=True, split="val", mapping=mapping)
    train_actions = ActionDataset(data_root / "action_train.jsonl", tokenizer, args.max_length,
                                  split="train", mapping=mapping)
    val_actions = ActionDataset(data_root / "action_val.jsonl", tokenizer, args.max_length,
                                split="val", mapping=mapping)
    train = JointDataset(evidence_train, train_actions, action=args.action_weight > 0, seed=args.seed)
    if not len(val) or not all(val_actions.counts.values()):
        raise ValueError("empty validation data or missing action category")
    if args.cf_weight > 0 and not train.ranking_pairs:
        raise ValueError("no verified counterfactual ranking pairs in train")
    plans = []
    for epoch in range(2):
        train.set_epoch(epoch)
        plans.append(train.statistics())
    train.set_epoch(0)
    print(json.dumps({"train": len(train), "val_pairs": len(val),
                      "train_overlong": evidence_train.overlong, "val_overlong": val.overlong,
                      "train_ranking_pairs": train.ranking_pairs, "val_ranking_pairs": val.ranking_pairs,
                      "train_action_targets": train.action_targets, "val_action_targets": len(val_actions),
                      "train_epoch_plans": plans, "val_action_categories": val_actions.counts,
                      "train_directional_ranking": evidence_train.directional_ranking,
                      "val_directional_ranking": val.directional_ranking,
                      "train_action_overlong": train_actions.overlong, "val_action_overlong": val_actions.overlong}), flush=True)
    params = [v for k,v in policy.named_parameters() if v.requires_grad]
    if not params or any("lora_" not in k for k,v in policy.named_parameters() if v.requires_grad):
        raise RuntimeError("only LoRA may be trainable")
    if any(p.requires_grad for p in policy.get_base_model().lm_head.parameters()):
        raise RuntimeError("original LM head must be frozen")
    kw = {"attention_backend": args.attention_backend, "cf_weight": args.cf_weight,
          "temperature": args.temperature, "action_weight": args.action_weight}
    total = math.ceil(math.ceil(len(train)/args.batch_size)/args.grad_accum)*args.epochs
    if args.max_steps > 0:
        total = min(total, args.max_steps)
    output.mkdir(parents=True, exist_ok=True)
    validation = []

    def save_adapter(model, directory, step):
        directory.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(directory/"adapter"))
        tokenizer.save_pretrained(str(directory/"adapter"))
        manifest = {"schema": CHECKPOINT_SCHEMA, "data_schema": SCHEMA,
                    "base_model": str(Path(args.model).resolve()), "lora_rank": args.lora_rank,
                    "lora_alpha": args.lora_alpha, "lora_target_modules": TARGET_MODULES,
                    "steps": step, "validation": validation, "config": vars(args),
                    "train_samples": len(train), "val_samples": len(val),
                    "objective": "complementary_paired_evidence_and_orchestration",
                    "train_action_targets": train.action_targets,
                    "val_action_targets": len(val_actions),
                    "train_epoch_plans": plans,
                    "val_action_categories": val_actions.counts}
        (directory/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")

    class SelectDirection(TrainerCallback):
        def on_epoch_begin(self, args, state, control, **kwargs):
            epoch = int(state.epoch or 0)
            train.set_epoch(epoch)
            print(json.dumps({"stage1_epoch": epoch + 1, **train.statistics()}), flush=True)
            return control

    class CheckGradient(TrainerCallback):
        checked = False
        def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
            if not self.checked:
                grads = [p.grad for n,p in model.named_parameters() if "lora_" in n and p.requires_grad and p.grad is not None]
                if not grads or not all(torch.isfinite(g).all() for g in grads) or not any(g.detach().abs().sum() > 0 for g in grads):
                    raise RuntimeError("CER failed to produce finite nonzero LoRA gradients")
                self.checked = True
            return control

    class CERTrainer(Trainer):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.model_accepts_loss_kwargs = False
            self.components = defaultdict(float)
            self.component_count = 0

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            results = [score_row(model, item, **kw) for item in inputs["cer_items"]]
            loss = torch.stack([x[0] for x in results]).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite CER loss")
            if model.training:
                self.component_count += len(results)
                for x in results:
                    self.components["prediction_nll"] += float(x[1].detach())
                    self.components["cf_loss"] += float(x[2].detach())
                    self.components["action_nll"] += float(x[3].detach())
            return (loss, {"loss": loss}) if return_outputs else loss

        def log(self, logs, *args, **kwargs):
            if "loss" in logs and self.component_count:
                logs = {**logs, **{k:v/self.component_count for k,v in self.components.items()}}
                self.components.clear()
                self.component_count = 0
            return super().log(logs, *args, **kwargs)

        def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
            with self.accelerator.autocast():
                score = evaluate(self.model, self.eval_dataset if eval_dataset is None else eval_dataset,
                                 val_actions, **kw)
            validation.append({"epoch": self.state.epoch, "step": self.state.global_step, **score})
            metrics = {f"{metric_key_prefix}_{k}":v for k,v in score.items() if isinstance(v,(int,float))}
            self.log(metrics)
            # Save validated adapters per epoch, not full optimizer states.
            save_adapter(self.model, output/f"step-{self.state.global_step}", self.state.global_step)
            self.control = self.callback_handler.on_evaluate(self.args, self.state, self.control, metrics)
            return metrics

    training_args = TrainingArguments(
        output_dir=str(output), per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=1, gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs, max_steps=total, learning_rate=args.lr,
        lr_scheduler_type="linear", warmup_steps=int(.03*total), max_grad_norm=1.,
        weight_decay=.01, bf16=True, fp16=False, gradient_checkpointing=False,
        remove_unused_columns=False, label_names=[], logging_steps=10, logging_first_step=True,
        eval_strategy="epoch", save_strategy="no", report_to="none",
        seed=args.seed, data_seed=args.seed, dataloader_num_workers=0)
    trainer = CERTrainer(model=policy, args=training_args, train_dataset=train,
                         eval_dataset=val, data_collator=collate,
                         optimizers=(torch.optim.AdamW(params, lr=args.lr, weight_decay=.01), None),
                         callbacks=[SelectDirection(), CheckGradient()])
    trainer.train()
    step = trainer.state.global_step
    if not validation or validation[-1]["step"] != step:
        trainer.evaluate()
    save_adapter(policy, output, step)


if __name__ == "__main__":
    main()
