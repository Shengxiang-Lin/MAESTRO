"""Stage 1: train shared Qwen3 LoRA via non-generative evidence losses."""
from __future__ import annotations
import argparse
from collections import Counter
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import random
import torch
from torch.utils.data import Dataset
from train_maestro_8b.belief.data import SCHEMA, STATES, RELATIONS
from train_maestro_8b.belief.model import EvidenceHead, evidence_loss, active_logits

TARGET_MODULES = ["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]

def chat_wrapped_prompt(tokenizer, prompt: str) -> tuple[str, int]:
    """Match Stage2's chat-template input; keep exact original report offsets."""
    if not hasattr(tokenizer, "apply_chat_template"):
        raise ValueError("Stage1 requires Qwen3 chat-template-compatible tokenizer")
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True,
    )
    if not isinstance(rendered, str):
        raise ValueError("Chat template did not render text")
    if rendered.count(prompt) != 1:
        raise ValueError("O1 prompt not uniquely embedded by chat template")
    return rendered, rendered.index(prompt)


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
        # Two live decoder graphs: avoid unverified activation-offload buffers.
        use_gradient_checkpointing=True, random_state=seed,
    )
    FastLanguageModel.for_training(policy, use_gradient_checkpointing=True)
    policy.config.use_cache = False
    backbone = policy.get_base_model().model
    count = check_checkpointing(backbone)
    print(f"[MAESTRO/Stage1] Unsloth decoder checkpointing: {count} modules",
          flush=True)
    return policy, backbone, tokenizer


def span_to_tokens(offsets, start, end):
    ids = [i for i,(a,b) in enumerate(offsets) if b>a and b>start and a<end]
    if not ids:
        raise ValueError("claim has no aligned token")
    return ids[0],ids[-1]+1


class EvidenceDataset(Dataset):
    def __init__(self, path, tokenizer, max_length):
        self.rows = []
        self.overlong = 0
        self.unsupervised = 0
        self.counts = Counter()
        self.semantic_counts = Counter()
        self.cf_rows = Counter()
        self.history_mass = 0.0
        with Path(path).open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row["schema"] != SCHEMA or not 1 <= len(row["histories"]) <= 2:
                    raise ValueError("invalid evidence row; run belief-export again for v3")
                if len(row["weights"]) != len(row["histories"]) or any(w<=0 for w in row["weights"]):
                    raise ValueError("invalid history weights")
                if not any(h["claims"] for h in row["histories"]):
                    self.unsupervised += 1
                    continue
                encoded = []
                for history in row["histories"]:
                    prompt,offset = chat_wrapped_prompt(tokenizer,history["prompt"])
                    enc = tokenizer(prompt,add_special_tokens=False,return_offsets_mapping=True,
                                    truncation=False)
                    if len(enc["input_ids"]) > max_length:
                        break
                    spans = []
                    for c in history["claims"]:
                        a,b = c["span"]
                        if not 0<=a<b<=len(history["prompt"]) or not 0<=c["state"]<4:
                            raise ValueError("invalid claim span or state")
                        spans.append(span_to_tokens(enc["offset_mapping"],a+offset,b+offset))
                    encoded.append((enc["input_ids"],spans))
                if len(encoded) != len(row["histories"]):
                    self.overlong += 1
                    continue
                self.rows.append((row,encoded))
                self.history_mass += sum(w for h,w in zip(row["histories"],row["weights"]) if h["claims"])
                self.cf_rows["invariant"] += any(not m["changed"] for m in row["matches"])
                self.cf_rows["revision"] += any(m["changed"] for m in row["matches"])
                for hist,w in zip(row["histories"],row["weights"]):
                    for c in hist["claims"]:
                        self.counts[c["state"]] += w
                    for e in hist["relations"]:
                        if len(e["labels"])!=len(RELATIONS):
                            raise ValueError("wrong relation schema; re-export Stage1 v3")
                        if e["labels"][0]>=0:
                            self.semantic_counts[e["labels"][1]] += w*e["semantic_weight"]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,i):
        return self.rows[i]


def collate_evidence(items, *, pad_token_id=0):
    """Flatten singleton/pair rows, right-pad histories to the batch maximum.

    Pair membership and all claim/edge indices remain row-local. Padding
    never changes original token offsets or participates in a claim span.
    """
    if not items:
        raise ValueError("empty evidence batch")
    histories=[]
    for row,encoded in items:
        if not encoded or len(encoded)!=len(row["histories"]):
            raise ValueError("invalid evidence batch row")
        histories.extend(ids for ids,_ in encoded)
    longest=max(map(len,histories))
    if min(map(len,histories))!=longest:
        # Aligned mask strides for memory-efficient SDPA on mixed lengths.
        longest=((longest+7)//8)*8
    ids=torch.full((len(histories),longest),pad_token_id,dtype=torch.long)
    attention=torch.zeros_like(ids)
    for i,tokens in enumerate(histories):
        ids[i,:len(tokens)]=torch.as_tensor(tokens,dtype=torch.long)
        attention[i,:len(tokens)]=1
    return {"evidence_items":items,"input_ids":ids,"attention_mask":attention}


def forward_batch(backbone,head,batch,device,**loss_kwargs):
    """One true batched decoder call, then variable-size per-row supervision."""
    items=batch["evidence_items"]
    ids=batch["input_ids"].to(device)
    attention=batch["attention_mask"].to(device)
    result=backbone(input_ids=ids,attention_mask=attention,use_cache=False,return_dict=True)
    hidden=result.last_hidden_state
    all_losses,all_outputs=[],[]
    cursor=0
    for row,encoded in items:
        outputs=[]
        for (tokens,spans),hist in zip(encoded,row["histories"]):
            # Right padding keeps spans and the last real token unchanged.
            length=len(tokens)
            outputs.append(head(hidden[cursor,:length],attention[cursor,:length],
                                spans,hist["relations"]))
            cursor+=1
        loss=evidence_loss(outputs,row,**loss_kwargs)
        all_losses.append(loss)
        all_outputs.append([(active_logits(s,loss_kwargs.get("state_weight")),r)
                            for s,r in outputs])
    if cursor!=hidden.shape[0]:
        raise ValueError("flattened history count mismatch")
    return all_losses,all_outputs


def forward(backbone,head,item,device,**loss_kwargs):
    losses,outputs=forward_batch(backbone,head,collate_evidence([item]),device,**loss_kwargs)
    return losses[0],outputs[0]


@torch.no_grad()
def evaluate(backbone,head,dataset,device,kwargs,*,batch_size=1,pad_token_id=0,show_progress=True):
    from tqdm.auto import tqdm
    backbone.eval()
    head.eval()
    confusion=torch.zeros((4,4),dtype=torch.long)
    relation=torch.zeros((len(RELATIONS),3),dtype=torch.long) # tp/fp/fn
    changed=unchanged=changed_correct=invariant_correct=0
    total=0.
    seen=set()
    with tqdm(total=len(dataset),desc="Stage1 validation",unit="sample",
              dynamic_ncols=True,disable=not show_progress) as progress:
        for start in range(0,len(dataset),batch_size):
            items=[dataset[i] for i in range(start,min(start+batch_size,len(dataset)))]
            batch=collate_evidence(items,pad_token_id=pad_token_id)
            losses,all_outputs=forward_batch(backbone,head,batch,device,**kwargs)
            for item,loss,outputs in zip(items,losses,all_outputs):
                row,_=item
                total+=float(loss["loss"])
                for hist,(s,r) in zip(row["histories"],outputs):
                    if hist["decision_id"] in seen:
                        continue
                    seen.add(hist["decision_id"])
                    for c,p in zip(hist["claims"],s.argmax(-1).tolist()):
                        confusion[c["state"],p]+=1
                    for edge,p in zip(hist["relations"],(r>=0).tolist()):
                        for k,(label,pred) in enumerate(zip(edge["labels"],p)):
                            if label<0:
                                continue
                            relation[k,0]+=int(label==1 and pred)
                            relation[k,1]+=int(label==0 and pred)
                            relation[k,2]+=int(label==1 and not pred)
                for m in row["matches"]:
                    i,j=m["clean"],m["faulty"]
                    a,b=outputs[0][0][i].argmax().item(),outputs[1][0][j].argmax().item()
                    x,y=row["histories"][0]["claims"][i]["state"],row["histories"][1]["claims"][j]["state"]
                    if m["changed"]:
                        changed+=1
                        changed_correct+=int(a==x and b==y)
                    else:
                        unchanged+=1
                        invariant_correct+=int(a==x and b==y)
            progress.update(len(items))
            progress.set_postfix(loss=f"{total/(start+len(items)):.4f}",refresh=False)
    per={}
    for k,name in enumerate(STATES):
        tp=int(confusion[k,k]); support=int(confusion[k].sum())
        den=int(confusion[k].sum()+confusion[:,k].sum())
        per[name]={"support":support,"recall":tp/support if support else None,
                   "trained":bool(kwargs["state_weight"][k]>0) if kwargs.get("state_weight") is not None else True,
                   "f1":2*tp/den if den else None}
    rel={}
    for name,(tp,fp,fn) in zip(RELATIONS,relation.tolist()):
        rel[name]={"support":tp+fn,"f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None}
    backbone.train()
    head.train()
    return {"loss":total/len(dataset),"state_accuracy":float(confusion.diag().sum()/confusion.sum()),
            "state_per_class":per,"macro_f1":sum(x["f1"] for x in per.values() if x["support"])/max(1,sum(x["support"]>0 for x in per.values())),
            "relation":rel,"changed_count":changed,"changed_accuracy":changed_correct/changed if changed else None,
            "invariant_count":unchanged,"invariant_accuracy":invariant_correct/unchanged if unchanged else None}


def balanced_weights(counts,size,device):
    """Inverse-square-root weights normalized to unit expected mass."""
    raw=[1/math.sqrt(counts[i]) if counts[i]>0 else 0. for i in range(size)]
    mass=sum(counts[i]*raw[i] for i in range(size))
    total=sum(counts.values())
    return torch.tensor([v*total/mass if mass else 0. for v in raw],device=device)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",default="base_models/Qwen3-8B")
    p.add_argument("--train_file",required=True)
    p.add_argument("--val_file",required=True)
    p.add_argument("--output_dir",required=True)
    p.add_argument("--max_length",type=int,default=12288)
    p.add_argument("--attention_backend",choices=["sdpa","flash_attention_2"],default="sdpa")
    p.add_argument("--epochs",type=int,default=1)
    p.add_argument("--max_steps",type=int,default=-1)
    p.add_argument("--grad_accum",type=int,default=4)
    p.add_argument("--batch_size",type=int,default=1)
    p.add_argument("--eval_batch_size",type=int,default=1)
    p.add_argument("--lr",type=float,default=1e-5)
    p.add_argument("--head_lr",type=float,default=2e-4)
    p.add_argument("--lora_rank",type=int,default=32)
    p.add_argument("--lora_alpha",type=int,default=64)
    p.add_argument("--relation_weight",type=float,default=.5)
    p.add_argument("--cf_weight",type=float,default=.3)
    p.add_argument("--background_weight",type=float,default=.25)
    p.add_argument("--head_size",type=int,default=256)
    precision=p.add_mutually_exclusive_group()
    precision.add_argument("--bf16_full",action="store_true",default=True)
    precision.add_argument("--load_in_4bit",dest="bf16_full",action="store_false")
    p.add_argument("--seed",type=int,default=17)
    args=p.parse_args(argv)
    if min(args.epochs,args.grad_accum,args.max_length,args.lora_rank,args.lora_alpha,args.head_size,args.batch_size,args.eval_batch_size)<1 or args.max_steps==0 or min(args.lr,args.head_lr)<=0 or min(args.relation_weight,args.cf_weight)<0:
        raise ValueError("invalid training config")
    if not 0 < args.background_weight <= 1:
        raise ValueError("background_weight must be in (0, 1]")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16-capable CUDA GPU required")
    if torch.cuda.device_count()!=1 or int(os.environ.get("WORLD_SIZE","1"))!=1:
        raise RuntimeError("Stage1 currently requires one visible GPU; set CUDA_VISIBLE_DEVICES")
    output=Path(args.output_dir)
    if output.exists() and any(output.iterdir()):
        raise ValueError("nonempty checkpoint directory; use a fresh path")
    torch.manual_seed(args.seed); random.seed(args.seed)
    # Import Unsloth before Transformers Trainer is initialized.
    policy,backbone,tokenizer=make_lora_backbone(args.model,load_in_4bit=not args.bf16_full,
        rank=args.lora_rank,alpha=args.lora_alpha,max_length=args.max_length,
        attention_backend=args.attention_backend,seed=args.seed)
    from transformers import TrainingArguments
    from train_maestro_8b.belief.trainer import make_evidence_trainer
    if not tokenizer.is_fast:
        raise ValueError("fast tokenizer required")
    train=EvidenceDataset(args.train_file,tokenizer,args.max_length)
    val=EvidenceDataset(args.val_file,tokenizer,args.max_length)
    if not len(train) or not len(val):
        raise ValueError("empty train/val after token-length filtering")
    print(json.dumps({"train":len(train),"val":len(val),"train_overlong":train.overlong,
        "val_overlong":val.overlong,"train_unsupervised":train.unsupervised,
        "val_unsupervised":val.unsupervised,"state_counts":dict(train.counts),
        "semantic_counts":dict(train.semantic_counts),"cf_rows":dict(train.cf_rows)}),flush=True)
    device=next(backbone.parameters()).device
    head=EvidenceHead(policy.config.hidden_size,args.head_size).to(device)
    params=[v for k,v in policy.named_parameters() if v.requires_grad]
    if not params or any("lora_" not in k for k,v in policy.named_parameters() if v.requires_grad):
        raise RuntimeError("only LoRA parameters may be trainable")
    total=math.ceil(math.ceil(len(train)/args.batch_size)/args.grad_accum)*args.epochs
    if args.max_steps>0:
        total=min(total,args.max_steps)
    weights=balanced_weights(train.counts,len(STATES),device)
    semantic_weights=balanced_weights(train.semantic_counts,2,device)
    # A missing semantic class is still a valid negative target for the
    # observed relation, unlike an unsupported categorical state output.
    kinds=sum(train.cf_rows[k]>0 for k in ("invariant","revision"))
    cf_scales=[len(train)/(kinds*train.cf_rows[k]) if train.cf_rows[k] else 0.
               for k in ("invariant","revision")]
    kwargs=dict(state_weight=weights,semantic_weight=semantic_weights,
                relation_weight=args.relation_weight,cf_weight=args.cf_weight,
                cf_scales=cf_scales,history_scale=train.history_mass/len(train),
                background_weight=args.background_weight)
    print(json.dumps({"active_states":[name for i,name in enumerate(STATES) if train.counts[i]>0],
                      "state_weights":weights.tolist(),"semantic_weights":semantic_weights.tolist(),
                      "cf_scales":cf_scales}),flush=True)
    output.mkdir(parents=True,exist_ok=True)
    policy.add_module("evidence_head",head)
    optimizer=torch.optim.AdamW([{"params":params,"lr":args.lr},
        {"params":list(head.parameters()),"lr":args.head_lr}],weight_decay=.01)
    training_args=TrainingArguments(
        output_dir=str(output), per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size, gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs, max_steps=total,
        learning_rate=args.lr, lr_scheduler_type="linear",
        warmup_steps=int(.03*total), max_grad_norm=1., weight_decay=.01,
        bf16=True, fp16=False, gradient_checkpointing=False,
        remove_unused_columns=False, label_names=[],
        logging_steps=10, logging_first_step=True,
        eval_strategy="epoch", save_strategy="no", report_to="none",
        seed=args.seed, data_seed=args.seed, dataloader_num_workers=0,
    )
    trainer=make_evidence_trainer(
        policy=policy, args=training_args, train_dataset=train, eval_dataset=val,
        optimizer=optimizer, loss_kwargs=kwargs, attention_backend=args.attention_backend,
        pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
    )
    trainer.train()
    step=trainer.state.global_step
    metrics=trainer.evidence_validation
    if not metrics or metrics[-1]["step"]!=step:
        trainer.evaluate()
    print(f"[MAESTRO/Stage1] Validation complete; saving adapter and evidence head to {output}",flush=True)
    del policy.evidence_head
    policy.save_pretrained(str(output/"adapter"))
    tokenizer.save_pretrained(str(output/"adapter"))
    torch.save(head.state_dict(),output/"evidence_head.pt")
    manifest={"schema":"maestro.stage1_belief_checkpoint.v2","base_model":str(Path(args.model).resolve()),
        "data_schema":SCHEMA,"trainer":"unsloth+transformers.Trainer",
        "lora_rank":args.lora_rank,"lora_alpha":args.lora_alpha,
        "lora_target_modules":TARGET_MODULES,"steps":step,"validation":metrics,
        "config":vars(args),"train_samples":len(train),"val_samples":len(val),
        "active_states":[name for i,name in enumerate(STATES) if train.counts[i]>0],
        "relations":list(RELATIONS),"state_weights":weights.tolist(),
        "semantic_weights":semantic_weights.tolist(),"cf_scales":cf_scales}
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
