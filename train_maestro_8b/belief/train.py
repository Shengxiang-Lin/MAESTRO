"""Stage 1: train shared Qwen3 LoRA via non-generative evidence losses."""
from __future__ import annotations
import argparse
from collections import Counter
from contextlib import nullcontext
import json
import math
from pathlib import Path
import random
import torch
from torch.utils.data import Dataset, DataLoader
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
                       attention_backend: str = "sdpa"):
    """PEFT CausalLM architecture matches the Stage2 LoRA target modules."""
    from transformers import AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    if attention_backend not in ("sdpa", "flash_attention_2"):
        raise ValueError("Unsupported attention backend")
    kwargs = {"dtype": torch.bfloat16,
              "attn_implementation": attention_backend}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        kwargs["device_map"] = {"": 0}
    base = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    base.config.use_cache = False
    if load_in_4bit:
        base = prepare_model_for_kbit_training(
            base, use_gradient_checkpointing=True,
        )
    else:
        base.requires_grad_(False)
        base.gradient_checkpointing_enable()
        base.enable_input_require_grads()
    config = LoraConfig(
        task_type="CAUSAL_LM", r=rank, lora_alpha=alpha,
        lora_dropout=0.0, bias="none", target_modules=TARGET_MODULES,
    )
    model = get_peft_model(base, config)
    # Stage1 calls the inner decoder directly, bypassing CausalLM.forward.
    # Verify that gradient checkpointing was propagated after PEFT wrapping.
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    if not load_in_4bit:
        model.to("cuda")
    # Avoid computing giant vocabulary logits in belief-only Stage1.
    # The LoRA projections are injected INTO Qwen's underlying model.
    backbone = model.get_base_model().model
    if not hasattr(backbone, "forward"):
        raise RuntimeError("Cannot access LoRA-enabled Qwen3 base model")
    count = check_checkpointing(backbone)
    print(f"[MAESTRO/Stage1] gradient_checkpointing_enabled: {count} modules",
          flush=True)
    return model, backbone



def span_to_tokens(offsets, start, end):
    ids = [i for i,(a,b) in enumerate(offsets) if b>a and b>start and a<end]
    if not ids:
        raise ValueError("claim has no aligned token")
    return ids[0],ids[-1]+1


class EvidenceDataset(Dataset):
    def __init__(self, path, tokenizer, max_length):
        self.rows = []
        self.overlong = 0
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
                    raise ValueError("invalid evidence row; run belief-export again for v2")
                if len(row["weights"]) != len(row["histories"]) or any(w<=0 for w in row["weights"]):
                    raise ValueError("invalid history weights")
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
                    if not spans:
                        raise ValueError("empty claim row")
                    encoded.append((enc["input_ids"],spans))
                if len(encoded) != len(row["histories"]):
                    self.overlong += 1
                    continue
                self.rows.append((row,encoded))
                self.history_mass += sum(row["weights"])
                self.cf_rows["invariant"] += any(not m["changed"] for m in row["matches"])
                self.cf_rows["revision"] += any(m["changed"] for m in row["matches"])
                for hist,w in zip(row["histories"],row["weights"]):
                    for c in hist["claims"]:
                        self.counts[c["state"]] += w
                    for e in hist["relations"]:
                        if len(e["labels"])!=len(RELATIONS):
                            raise ValueError("wrong relation schema; re-export Stage1 v2")
                        if e["labels"][0]>=0:
                            self.semantic_counts[e["labels"][1]] += w*e["semantic_weight"]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,i):
        return self.rows[i]


def forward(backbone,head,item,device,**loss_kwargs):
    row,encoded = item
    outputs=[]
    for (ids,spans),hist in zip(encoded,row["histories"]):
        ids=torch.tensor([ids],device=device)
        attention=torch.ones_like(ids)
        result=backbone(input_ids=ids,attention_mask=attention,use_cache=False,return_dict=True)
        outputs.append(head(result.last_hidden_state[0],attention[0],spans,hist["relations"]))
    loss=evidence_loss(outputs,row,**loss_kwargs)
    outputs=[(active_logits(s,loss_kwargs.get("state_weight")),r) for s,r in outputs]
    return loss,outputs


@torch.no_grad()
def evaluate(backbone,head,dataset,device,kwargs):
    backbone.eval()
    head.eval()
    confusion=torch.zeros((4,4),dtype=torch.long)
    relation=torch.zeros((len(RELATIONS),3),dtype=torch.long) # tp/fp/fn
    changed=unchanged=changed_correct=invariant_correct=0
    total=0.
    seen=set()
    for item in dataset:
        row,_=item
        loss,outputs=forward(backbone,head,item,device,**kwargs)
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
    p.add_argument("--batch_size",type=int,default=1,choices=[1])
    p.add_argument("--lr",type=float,default=1e-5)
    p.add_argument("--head_lr",type=float,default=2e-4)
    p.add_argument("--lora_rank",type=int,default=32)
    p.add_argument("--lora_alpha",type=int,default=64)
    p.add_argument("--relation_weight",type=float,default=.5)
    p.add_argument("--cf_weight",type=float,default=.3)
    p.add_argument("--head_size",type=int,default=256)
    p.add_argument("--bf16_full",action="store_true")
    p.add_argument("--seed",type=int,default=17)
    args=p.parse_args(argv)
    if min(args.epochs,args.grad_accum,args.max_length,args.lora_rank,args.lora_alpha,args.head_size)<1 or args.max_steps==0 or min(args.lr,args.head_lr)<=0 or min(args.relation_weight,args.cf_weight)<0:
        raise ValueError("invalid training config")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16-capable CUDA GPU required")
    torch.manual_seed(args.seed); random.seed(args.seed)
    from transformers import AutoTokenizer,get_linear_schedule_with_warmup
    tokenizer=AutoTokenizer.from_pretrained(args.model,use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError("fast tokenizer required")
    train=EvidenceDataset(args.train_file,tokenizer,args.max_length)
    val=EvidenceDataset(args.val_file,tokenizer,args.max_length)
    if not len(train) or not len(val):
        raise ValueError("empty train/val after token-length filtering")
    print(json.dumps({"train":len(train),"val":len(val),"train_overlong":train.overlong,
        "val_overlong":val.overlong,"state_counts":dict(train.counts),
        "semantic_counts":dict(train.semantic_counts),"cf_rows":dict(train.cf_rows)}),flush=True)
    policy,backbone=make_lora_backbone(args.model,load_in_4bit=not args.bf16_full,
        rank=args.lora_rank,alpha=args.lora_alpha,max_length=args.max_length,
        attention_backend=args.attention_backend)
    device=next(backbone.parameters()).device
    head=EvidenceHead(policy.config.hidden_size,args.head_size).to(device)
    params=[v for k,v in policy.named_parameters() if v.requires_grad]
    if not params or any("lora_" not in k for k,v in policy.named_parameters() if v.requires_grad):
        raise RuntimeError("only LoRA parameters may be trainable")
    optimizer=torch.optim.AdamW([{"params":params,"lr":args.lr},
        {"params":list(head.parameters()),"lr":args.head_lr}],weight_decay=.01)
    total=math.ceil(len(train)/args.grad_accum)*args.epochs
    if args.max_steps>0:
        total=min(total,args.max_steps)
    scheduler=get_linear_schedule_with_warmup(optimizer,int(.03*total),total)
    weights=balanced_weights(train.counts,len(STATES),device)
    semantic_weights=balanced_weights(train.semantic_counts,2,device)
    # A missing semantic class is still a valid negative target for the
    # observed relation, unlike an unsupported categorical state output.
    kinds=sum(train.cf_rows[k]>0 for k in ("invariant","revision"))
    cf_scales=[len(train)/(kinds*train.cf_rows[k]) if train.cf_rows[k] else 0.
               for k in ("invariant","revision")]
    kwargs=dict(state_weight=weights,semantic_weight=semantic_weights,
                relation_weight=args.relation_weight,cf_weight=args.cf_weight,
                cf_scales=cf_scales,history_scale=train.history_mass/len(train))
    print(json.dumps({"active_states":[name for i,name in enumerate(STATES) if train.counts[i]>0],
                      "state_weights":weights.tolist(),"semantic_weights":semantic_weights.tolist(),
                      "cf_scales":cf_scales}),flush=True)
    output=Path(args.output_dir)
    if output.exists() and any(output.iterdir()):
        raise ValueError("nonempty checkpoint directory")
    output.mkdir(parents=True,exist_ok=True)
    step=0; metrics=[]
    policy.train(); head.train()
    loader=DataLoader(train,batch_size=None,shuffle=True,collate_fn=lambda x:x)
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(args.epochs):
        for i,item in enumerate(loader):
            size=min(args.grad_accum,len(train)-(i//args.grad_accum)*args.grad_accum)
            with safe_attention_context(args.attention_backend):
                losses,_=forward(backbone,head,item,device,**kwargs)
                if not torch.isfinite(losses["loss"]):
                    raise RuntimeError("nonfinite evidence loss")
                (losses["loss"]/size).backward()
            if (i+1)%args.grad_accum==0 or i+1==len(train):
                if step==0 and not any(v.grad is not None and torch.isfinite(v.grad).all() and v.grad.abs().sum()>0 for v in params):
                    raise RuntimeError("no LoRA gradient")
                torch.nn.utils.clip_grad_norm_(params+list(head.parameters()),1.,error_if_nonfinite=True)
                optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
                step+=1
                if step==1 or step%10==0:
                    print(json.dumps({"step":step,**{k:float(v.detach()) for k,v in losses.items()}}),flush=True)
                if step>=total:
                    break
        with safe_attention_context(args.attention_backend):
            score=evaluate(backbone,head,val,device,kwargs)
        metrics.append({"epoch":epoch+1,"step":step,**score})
        print(json.dumps(metrics[-1]),flush=True)
        if step>=total:
            break
    policy.save_pretrained(str(output/"adapter"))
    tokenizer.save_pretrained(str(output/"adapter"))
    torch.save(head.state_dict(),output/"evidence_head.pt")
    manifest={"schema":"maestro.stage1_belief_checkpoint.v2","base_model":str(Path(args.model).resolve()),
        "data_schema":SCHEMA,"lora_rank":args.lora_rank,"lora_alpha":args.lora_alpha,
        "lora_target_modules":TARGET_MODULES,"steps":step,"validation":metrics,
        "config":vars(args),"train_samples":len(train),"val_samples":len(val),
        "active_states":[name for i,name in enumerate(STATES) if train.counts[i]>0],
        "relations":list(RELATIONS),"state_weights":weights.tolist(),
        "semantic_weights":semantic_weights.tolist(),"cf_scales":cf_scales}
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
