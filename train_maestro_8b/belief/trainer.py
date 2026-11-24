"""Native HF Trainer with exact-span paired evidence loss, not token-label SFT."""
from __future__ import annotations
import torch
from functools import partial


def make_evidence_trainer(*, policy, args, train_dataset, eval_dataset,
                          optimizer, loss_kwargs, attention_backend, pad_token_id=0):
    from transformers import Trainer, TrainerCallback
    from train_maestro_8b.belief.train import collate_evidence, forward_batch, evaluate, safe_attention_context

    class CheckLoRAGradients(TrainerCallback):
        def __init__(self):
            self.checked=False

        def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
            if not self.checked:
                grads=[p.grad for n,p in model.named_parameters()
                       if "lora_" in n and p.requires_grad and p.grad is not None]
                if not grads or not all(torch.isfinite(g).all() for g in grads) or not any(
                        g.detach().abs().sum()>0 for g in grads):
                    raise RuntimeError("Stage1 did not produce a finite nonzero LoRA gradient")
                self.checked=True
            return control

    class EvidenceTrainer(Trainer):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.model_accepts_loss_kwargs=False
            self.evidence_validation=[]
            self._components={}
            self._component_count=0

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            backbone=model.get_base_model().model
            head=model.evidence_head
            device=next(head.parameters()).device
            with safe_attention_context(attention_backend):
                row_losses,_=forward_batch(backbone,head,inputs,device,**loss_kwargs)
                # Keep the original per-row weighting; pairs count as one row.
                losses={name:torch.stack([r[name] for r in row_losses]).mean()
                        for name in row_losses[0]}
            loss=losses["loss"]
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite evidence loss")
            if model.training:
                self._component_count+=1
                for name,value in losses.items():
                    if name!="loss":
                        self._components[name]=self._components.get(name,0.)+float(value.detach())
            return (loss,{"loss":loss}) if return_outputs else loss

        def log(self, logs, *args, **kwargs):
            if "loss" in logs and self._component_count:
                logs={**logs,**{k:v/self._component_count for k,v in self._components.items()}}
                self._components.clear()
                self._component_count=0
            return super().log(logs,*args,**kwargs)

        def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
            dataset=self.eval_dataset if eval_dataset is None else eval_dataset
            model=self.model
            backbone=model.get_base_model().model
            head=model.evidence_head
            device=next(head.parameters()).device
            with self.accelerator.autocast(), safe_attention_context(attention_backend):
                score=evaluate(backbone,head,dataset,device,loss_kwargs,
                    batch_size=self.args.per_device_eval_batch_size,pad_token_id=pad_token_id,
                    show_progress=not self.args.disable_tqdm)
            result={"epoch":self.state.epoch,"step":self.state.global_step,**score}
            self.evidence_validation.append(result)
            metrics={f"{metric_key_prefix}_{k}":v for k,v in score.items()
                     if isinstance(v,(int,float))}
            self.log(metrics)
            self.control=self.callback_handler.on_evaluate(self.args,self.state,self.control,metrics)
            return metrics

    return EvidenceTrainer(model=policy,args=args,train_dataset=train_dataset,
                           eval_dataset=eval_dataset,data_collator=partial(collate_evidence,pad_token_id=pad_token_id),
                           optimizers=(optimizer,None),callbacks=[CheckLoRAGradients()])
