"""Stage 1: counterfactual evidence Thinking, LoRA only."""
from __future__ import annotations
import argparse
from collections import defaultdict
from contextlib import nullcontext
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import random
import torch
from torch.utils.data import Dataset
from torch.utils.checkpoint import checkpoint

from dataset.tokenization import extract_token_ids
from .data import SCHEMA, TRANSITION_SCHEMA, TARGET_TYPE
from .continuation import continuation_tokens
from .grounding import original_prompt, valid_implication
from .objectives import candidate_keys, row_objective, sequence_score, sequence_span_scores
from .token_cache import load_or_build
from .checkpoints import (publish_checkpoint, resume_signature, select_resume,
                          verify_resume, write_manifest)
from .config import load_config as load_evidence_config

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



CHECKPOINT_SCHEMA = "maestro.stage1_cer_checkpoint.v7"


def text_tokenizer(processor_or_tokenizer):
    """Use the text interface for CER, including multimodal Unsloth loaders."""
    tokenizer = getattr(processor_or_tokenizer, "tokenizer", processor_or_tokenizer)
    if tokenizer is not processor_or_tokenizer:
        # A processor can own the native template instead of its text tokenizer.
        template = getattr(processor_or_tokenizer, "chat_template", None)
        if template:
            tokenizer.chat_template = template
    return tokenizer


def thinking_prefix(tokenizer, prompt):
    """Render and verify the exact native assistant prefix once per prompt."""
    original_prompt({"prompt": prompt})
    rendered = tokenizer.apply_chat_template(
        prompt, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    if not isinstance(rendered, str) or not rendered:
        raise ValueError("invalid Qwen3 generation prefix")
    tail = rendered.rstrip()
    if tail.endswith("</think>"):
        raise ValueError("Thinking template already closed the reasoning block")
    if tail.endswith("<think>"):
        opening = "" if rendered.endswith("\n") else "\n"
    else:
        if not tail.endswith("<|im_start|>assistant"):
            raise ValueError("unrecognized Qwen3 assistant generation boundary")
        opening = "<think>\n"
    prefix = extract_token_ids(tokenizer.apply_chat_template(
        prompt, tokenize=True, add_generation_prompt=True, enable_thinking=True))
    return rendered, prefix, opening


def thinking_target(tokenizer, prepared, implication):
    """Still tokenize the complete sequence to detect boundary merges."""
    if not valid_implication(implication):
        raise ValueError("invalid Thinking supervision")
    rendered, prefix, opening = prepared
    full = extract_token_ids(tokenizer(rendered + opening + implication.strip(),
                                       add_special_tokens=False))
    if full[:len(prefix)] != prefix or len(full) <= len(prefix):
        raise ValueError("non-exact Qwen3 token boundary")
    if tokenizer.eos_token_id in full[len(prefix):]:
        raise ValueError("EOS inside partial Thinking target")
    return full, len(prefix)


def thinking_sequence(tokenizer, prompt, implication):
    """Score a partial native Thinking prefix, never its termination or an action."""
    return thinking_target(tokenizer, thinking_prefix(tokenizer, prompt), implication)


def tokenize_pairs(lines, tokenizer, *, split, mapping, schema=SCHEMA):
    # Identical clean prompts can recur across fault pairs. Bounded reuse avoids
    # holding every rendered prompt in memory; each candidate still checks its
    # exact full-sequence prefix against the native tokenization.
    @lru_cache(maxsize=256)
    def prepare(content):
        return thinking_prefix(tokenizer, [{"role": "user", "content": content}])

    seen = set()
    for line in lines:
        row = json.loads(line)
        if row.get("schema") != schema:
            raise ValueError("wrong Thinking CER schema; run evidence-export")
        if row["pair_id"] in seen or (mapping is not None and mapping.get(row["scene_id"]) != split):
            raise ValueError("duplicate or cross-split evidence pair")
        seen.add(row["pair_id"])
        sides = row["sides"]
        if set(sides) != {"clean", "untrusted"}:
            raise ValueError("missing paired side")
        pair = {}
        for side, other in (("clean", "untrusted"), ("untrusted", "clean")):
            current = sides[side]
            eligible = current["ranking_eligible"]
            if type(eligible) is not bool:
                raise ValueError("invalid ranking eligibility")
            answers = {"supported": current["implication"], "counterfactual": sides[other]["implication"]}
            if eligible and answers["supported"] == answers["counterfactual"]:
                raise ValueError("identical contrastive targets")
            prompt = original_prompt(current)
            prepared = prepare(prompt[0]["content"])
            evidence = {key: thinking_target(tokenizer, prepared, answers[key])
                        for key in candidate_keys(eligible)}
            pair[side] = {"rank": eligible, "candidates": evidence,
                          "scenario": row["audit"]["scenario"], "side": side}
            if schema == TRANSITION_SCHEMA:
                pair[side]["continuation"] = continuation_tokens(tokenizer, prepared, current, evidence["supported"][0])
        yield pair


class CERDataset(Dataset):
    """One item per original pair, both directions under exact O1 prompts."""
    def __init__(self, path, tokenizer, max_length, *, ranking=True, split=None,
                 mapping=None, cache_dir=None, schema=SCHEMA):
        self.rows = []
        self.overlong = 0
        self.ranking_pairs = 0
        self.directional_ranking = {"clean": 0, "untrusted": 0}
        self.generation_coverage = {"clean": 0, "untrusted": 0}
        pairs, self.cache_hit = load_or_build(
            path, tokenizer=tokenizer, schema=schema, split=split, mapping=mapping,
            directory=cache_dir,
            build=lambda lines: tokenize_pairs(lines, tokenizer, split=split, mapping=mapping, schema=schema))
        for pair in pairs:
            # Same filtering for CF and SFT-only ablations; never discard the
            # length checks of eligible negative candidates.
            if (any(len(ids) > max_length for item in pair.values()
                   for ids, _ in item["candidates"].values())
                    or any(len(item.get("continuation", {}).get("ids", [])) > max_length for item in pair.values())):
                self.overlong += 1
                continue
            for side, item in pair.items():
                item["rank"] = item["rank"] and ranking
                if not item["rank"]:
                    item["candidates"].pop("counterfactual", None)
                self.directional_ranking[side] += int(item["rank"])
                if schema == TRANSITION_SCHEMA:
                    c = item["continuation"]
                    self.generation_coverage[side] += int(c["generation_start"] < len(c["ids"]))
            self.rows.append(pair)
            self.ranking_pairs += int(any(v["rank"] for v in pair.values()))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]

    def evaluation_rows(self):
        for pair in self.rows:
            for side in ("clean", "untrusted"):
                yield pair[side]


class PairedDataset(Dataset):
    """Balanced deterministic complementary directions, no independent action pool."""
    def __init__(self, evidence, *, seed=17):
        if evidence.overlong or not len(evidence):
            raise ValueError("empty or overlong Thinking CER data; no silent truncation")
        self.evidence, self.seed = evidence, seed
        self.ranking_pairs = evidence.ranking_pairs
        order = list(range(len(evidence)))
        random.Random(seed).shuffle(order)
        self.clean = set(order[:len(order)//2])
        self.set_epoch(0)

    def set_epoch(self, epoch):
        self.plan = ["clean" if ((i in self.clean) != bool(epoch % 2)) else "untrusted"
                     for i in range(len(self.evidence))]

    def statistics(self):
        sides = {"clean": 0, "untrusted": 0}
        ranks = {"clean": 0, "untrusted": 0}
        for index, side in enumerate(self.plan):
            sides[side] += 1
            ranks[side] += int(self.evidence[index][side]["rank"])
        result = {"evidence_sides": sides, "ranking_by_side": ranks,
                  "sequence_scores": len(self) + sum(ranks.values())}
        if len(self) and "continuation" in self[0]:
            coverage = {"clean": 0, "untrusted": 0}
            for index, side in enumerate(self.plan):
                c = self.evidence[index][side]["continuation"]
                coverage[side] += int(c["generation_start"] < len(c["ids"]))
            result["generation_by_side"] = coverage
            result["sequence_scores"] += len(self)
        return result

    def __len__(self):
        return len(self.evidence)

    def __getitem__(self, index):
        return self.evidence[index][self.plan[index]]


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


def score_continuation(model, continuation, *, attention_backend):
    base = model.get_base_model()
    backbone, head = base.model, base.lm_head
    ids = torch.tensor(continuation["ids"], dtype=torch.long, device=next(backbone.parameters()).device)
    start, boundary = continuation["start"], continuation["generation_start"]
    def run(ids):
        spans = [(start, boundary), (boundary, len(ids))]
        close = continuation["closure"]
        if close is not None:
            spans += [(close, close+1), (len(ids)-1, len(ids))]
        scores = sequence_span_scores(backbone, head, ids, spans,
            attention_context=lambda: safe_attention_context(attention_backend))
        # Explicit boundary weighting prevents long JSON from diluting the two
        # critical termination tokens. No boundary loss for a partial target.
        generation = scores[1] if close is None else .5*scores[1] + .25*(scores[2]+scores[3])
        return torch.stack((scores[0], generation))
    return checkpoint(run, ids, use_reentrant=False) if torch.is_grad_enabled() else run(ids)


def score_row(model, item, *, attention_backend="sdpa", cf_weight=.3, temperature=1., transition_weight=1., generation_weight=.5):
    scores = {key: score_candidate(model, *tokens, attention_backend=attention_backend)
              for key, tokens in item["candidates"].items()}
    result = row_objective(scores, item["rank"], cf_weight=cf_weight, temperature=temperature)
    if "continuation" not in item:
        return result
    loss, pred, cf, margins = result
    transition, generation = -score_continuation(model, item["continuation"], attention_backend=attention_backend)
    return (loss + transition_weight * transition + generation_weight * generation, pred, cf, margins, transition, generation)


def evaluate(model, dataset, *, attention_backend="sdpa", cf_weight=.3,
             temperature=1., transition_weight=1., generation_weight=.5):
    """Evaluate both directions of each held-out pair."""
    from tqdm.auto import tqdm
    was_training = model.training
    model.eval()
    totals = defaultdict(float)
    groups = defaultdict(lambda: defaultdict(float))
    directions = defaultdict(lambda: defaultdict(float))
    try:
        with torch.no_grad():
            for item in tqdm(dataset.evaluation_rows(), total=2*len(dataset), desc="CER validation (both sides)", unit="row"):
                result = score_row(model, item, attention_backend=attention_backend,
                    cf_weight=cf_weight, temperature=temperature, transition_weight=transition_weight,
                    generation_weight=generation_weight)
                loss, pred, cf, margins = result[:4]
                for acc in (totals, groups[item["scenario"]], directions[item["side"]]):
                    acc["rows"] += 1
                    acc["loss"] += float(loss)
                    acc["prediction_nll"] += float(pred)
                    acc["cf_loss"] += float(cf)
                    if len(result) > 4:
                        acc["transition_nll"] += float(result[4])
                        acc["transition_rows"] += 1
                        c = item["continuation"]
                        if c["generation_start"] < len(c["ids"]):
                            acc["generation_rows"] += 1
                            acc["generation_nll"] += float(result[5])
                    if margins.numel():
                        acc["ranking_pairs"] += 1
                        acc["ranking_correct"] += int((margins > 0).sum())
                        acc["margin"] += float(margins.mean())
        def finish(acc):
            n, pairs = int(acc["rows"]), int(acc["ranking_pairs"])
            extra = ({"transition_nll": acc["transition_nll"]/acc["transition_rows"],
                      "generation_rows": int(acc["generation_rows"]),
                      "generation_nll": acc["generation_nll"]/acc["generation_rows"] if acc["generation_rows"] else None}
                     if acc.get("transition_rows") else {})
            return {**extra, "rows": n, "loss": acc["loss"]/n, "prediction_nll": acc["prediction_nll"]/n,
                    "cf_loss": acc["cf_loss"]/n, "ranking_pairs": pairs,
                    "pairwise_accuracy": acc["ranking_correct"]/pairs if pairs else None,
                    "mean_margin": acc["margin"]/pairs if pairs else None}
        return {**finish(totals),
                "by_scenario": {k: finish(v) for k, v in sorted(groups.items())},
                "by_side": {k: finish(v) for k, v in sorted(directions.items())}}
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
    p.add_argument("--cf_weight", type=float, default=defaults["cf_weight"])
    p.add_argument("--temperature", type=float, default=defaults["temperature"])
    p.add_argument("--transition_weight", type=float, default=None)
    p.add_argument("--generation_weight", type=float, default=None)
    precision = p.add_mutually_exclusive_group()
    precision.add_argument("--bf16_full", action="store_true", default=defaults["bf16_full"])
    precision.add_argument("--load_in_4bit", dest="bf16_full", action="store_false")
    p.add_argument("--seed", type=int, default=defaults["seed"])
    p.add_argument("--check_only", action="store_true", help="Validate tokenization and data without loading weights")
    args = p.parse_args(argv)
    resolve_model_config(args)
    if min(args.epochs, args.grad_accum, args.max_length, args.lora_rank, args.lora_alpha, args.batch_size, args.save_steps, args.save_total_limit) < 1 or args.max_steps == 0 or args.lr <= 0 or not math.isfinite(args.cf_weight) or args.cf_weight < 0 or not math.isfinite(args.temperature) or args.temperature <= 0:
        raise ValueError("invalid CER training configuration")
    output = Path(args.output_dir).expanduser().resolve()
    resume = None if args.check_only else select_resume(output, args.resume_from_checkpoint)
    if args.check_only:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    else:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported() or torch.cuda.device_count() != 1 or int(os.environ.get("WORLD_SIZE", "1")) != 1:
            raise RuntimeError("CER Stage1 requires exactly one visible BF16-capable CUDA GPU")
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
    from train_maestro.data.shared import MANIFEST, verify_shared
    if (data_root / MANIFEST).exists():
        verify_shared(data_root)
    metadata = json.loads((data_root / "summary.json").read_text())
    schema = metadata.get("schema")
    expected = {SCHEMA: "deterministic_public_implication_prefix", TRANSITION_SCHEMA: TARGET_TYPE}
    if schema not in expected or metadata.get("target_type") != expected[schema]:
        raise ValueError("training requires a verified v7/v8 export")
    if schema == TRANSITION_SCHEMA:
        args.transition_weight = 1. if args.transition_weight is None else args.transition_weight
        args.generation_weight = .5 if args.generation_weight is None else args.generation_weight
        if any(not math.isfinite(v) or v < 0 for v in (args.transition_weight, args.generation_weight)):
            raise ValueError("invalid v8 loss weights")
    else:
        if args.transition_weight is not None or args.generation_weight is not None:
            raise ValueError("v8 loss weights require v8 data")
        # Retain v7 native checkpoint resume signature.
        del args.transition_weight, args.generation_weight
    mapping = json.loads((data_root / "splits.json").read_text())["scene_to_split"]
    cache_dir = data_root / "token_cache"
    evidence_train = CERDataset(args.train_file, tokenizer, args.max_length,
                                ranking=args.cf_weight > 0, split="train", mapping=mapping,
                                cache_dir=cache_dir, schema=schema)
    val = CERDataset(args.val_file, tokenizer, args.max_length, ranking=True, split="val",
                     mapping=mapping, cache_dir=cache_dir, schema=schema)
    train = PairedDataset(evidence_train, seed=args.seed)
    if not len(val) or val.overlong:
        raise ValueError("empty or overlong validation data")
    if args.cf_weight > 0 and not train.ranking_pairs:
        raise ValueError("no verified counterfactual ranking pairs in train")
    plans = []
    for epoch in range(2):
        train.set_epoch(epoch)
        plans.append(train.statistics())
    train.set_epoch(0)
    print(json.dumps({"train": len(train), "val_pairs": len(val),
                      "train_overlong": evidence_train.overlong, "val_overlong": val.overlong,
                      "token_cache": {"train_hit": evidence_train.cache_hit, "val_hit": val.cache_hit},
                      "train_ranking_pairs": train.ranking_pairs, "val_ranking_pairs": val.ranking_pairs,
                      "train_epoch_plans": plans,
                      "train_directional_ranking": evidence_train.directional_ranking,
                      "val_directional_ranking": val.directional_ranking}), flush=True)
    if schema == TRANSITION_SCHEMA:
        coverage = {"train": evidence_train.generation_coverage, "val": val.generation_coverage}
        print(json.dumps({"v8_generation_coverage": coverage, "weights": {"transition": args.transition_weight, "generation": args.generation_weight}}), flush=True)
        if args.generation_weight > 0 and any(not count for group in coverage.values() for count in group.values()):
            raise ValueError("v8 has no complete response supervision in at least one train/val direction")
        if args.generation_weight > 0 and any(count < len(ds)/2 for ds in (evidence_train, val) for count in ds.generation_coverage.values()):
            print("[MAESTRO/Stage1] WARNING: <50% complete response coverage; inspect audit before full training", flush=True)
    if args.check_only:
        print("Thinking CER data/tokenizer preflight passed", flush=True)
        return
    from transformers import TrainingArguments, Trainer, TrainerCallback
    params = [v for k,v in policy.named_parameters() if v.requires_grad]
    if not params or any("lora_" not in k for k,v in policy.named_parameters() if v.requires_grad):
        raise RuntimeError("only LoRA may be trainable")
    if any(p.requires_grad for p in policy.get_base_model().lm_head.parameters()):
        raise RuntimeError("original LM head must be frozen")
    kw = {"attention_backend": args.attention_backend, "cf_weight": args.cf_weight,
          "temperature": args.temperature}
    if schema == TRANSITION_SCHEMA:
        kw.update(transition_weight=args.transition_weight, generation_weight=args.generation_weight)
    total = math.ceil(math.ceil(len(train)/args.batch_size)/args.grad_accum)*args.epochs
    if args.max_steps > 0:
        total = min(total, args.max_steps)
    output.mkdir(parents=True, exist_ok=True)
    signature = resume_signature(args, tokenizer, total)
    validation = verify_resume(resume, signature)

    def checkpoint_manifest(step, kind):
        return {"schema": CHECKPOINT_SCHEMA, "data_schema": schema,
                    "base_model": str(Path(args.model).resolve()), "lora_rank": args.lora_rank,
                    "lora_alpha": args.lora_alpha, "lora_target_modules": args.lora_target_modules,
                    "steps": step, "validation": validation, "config": vars(args),
                    "train_samples": len(train), "val_samples": len(val),
                    "objective": "paired_evidence_transition" if schema == TRANSITION_SCHEMA else "paired_partial_evidence_thinking",
                    "unified_manifest_sha256": metadata["manifest_sha256"],
                    "target_type": metadata["target_type"],
                    "train_epoch_plans": plans, "kind": kind,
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
                    if len(x) > 4:
                        self.components["transition_nll"] += float(x[4].detach())
                        self.components["generation_nll_per_row"] += float(x[5].detach())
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
    trainer = CERTrainer(model=policy, args=training_args, train_dataset=train,
                         eval_dataset=val, data_collator=collate, processing_class=tokenizer,
                         optimizers=(torch.optim.AdamW(params, lr=args.lr, weight_decay=.01), None),
                         callbacks=[SelectDirection(), CheckGradient(), SaveCheckpoint()])
    trainer.train(resume_from_checkpoint=str(resume[0]) if resume else None)
    step = trainer.state.global_step
    if not validation or validation[-1]["step"] != step:
        trainer.evaluate()
    policy.save_pretrained(str(output / "adapter"))
    tokenizer.save_pretrained(str(output / "adapter"))
    write_manifest(output, checkpoint_manifest(step, "final_adapter"))


if __name__ == "__main__":
    main()
